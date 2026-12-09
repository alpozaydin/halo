"""python -I run_module.py <repo_root> <module> [args...]: run a module from repo_root under isolated mode."""
import runpy, sys
root, module = sys.argv[1], sys.argv[2]
sys.path.insert(0, root)
sys.argv = [module] + sys.argv[3:]
runpy.run_module(module, run_name="__main__", alter_sys=True)
