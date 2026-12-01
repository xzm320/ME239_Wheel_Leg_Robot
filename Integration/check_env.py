"""Print the Python and package versions used for the integration runs."""
import importlib
import platform
import sys

print('python', sys.version.split()[0], platform.platform())
for name in ('mujoco', 'numpy', 'scipy', 'matplotlib', 'osqp', 'imageio', 'imageio_ffmpeg', 'PIL'):
    try:
        module = importlib.import_module(name)
        print(f'{name:15s} {getattr(module, "__version__", "ok")}')
    except Exception as error:  # report every missing package, do not stop
        print(f'{name:15s} MISSING ({type(error).__name__}: {error})')
