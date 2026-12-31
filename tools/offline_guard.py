"""Additional application-level checks for the one-process offline validation commands.

These hooks cover CPython audit events, not native code or the rest of the machine.
They supplement the host's normal protections.
"""
import sys
from collections import Counter

BLOCKED = frozenset({
    "os.symlink", "os.link", "socket.connect", "socket.getaddrinfo", "socket.sendto",
    "socket.gethostbyname", "socket.gethostbyaddr", "subprocess.Popen", "os.system",
    "os.spawn", "os.exec", "os.startfile",
})


def install():
    refused = Counter()

    def guard(event, arguments):
        if event in BLOCKED:
            refused[event] += 1
            if event == "subprocess.Popen":
                # Report only the attempted executable, never its arguments.
                executable = str(arguments[0]).replace("\\", "/").rsplit("/", 1)[-1]
                frame = sys._getframe(1)
                origin = []
                while frame is not None and len(origin) < 4:
                    module = frame.f_globals.get("__name__", "")
                    if module != "subprocess" and not module.startswith("importlib"):
                        origin.append(module + "." + frame.f_code.co_name)
                    frame = frame.f_back
                print("Denied child process:", executable, "via", " <- ".join(origin), flush=True)
            raise PermissionError(f"Offline check denied {event}")

    sys.addaudithook(guard)
    return refused
