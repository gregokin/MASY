"""Keep temporary native snapshot imports local to their owning test."""
import sys


def snapshot_imports(test, path):
    roots = ("maple", "maple_syrup", "leaf")
    def native(name):
        return any(name == prefix or name.startswith(prefix + ".") for prefix in roots)
    previous = {k: v for k, v in sys.modules.items() if native(k)}
    for key in previous:
        sys.modules.pop(key, None)
    def restore():
        for key in list(sys.modules):
            if native(key):
                sys.modules.pop(key, None)
        sys.modules.update(previous)
    test.addCleanup(restore)
    sys.path.insert(0, path)
    test.addCleanup(sys.path.remove, path)
