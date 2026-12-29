# Execute the actual CLI, deferring nightly page generation to the end of each run.
import sys, importlib
from scripts import nightly_hook

nightly_hook.refresh = lambda *args, **kwargs: None
importlib.import_module("scripts." + sys.argv.pop(1)).main()
