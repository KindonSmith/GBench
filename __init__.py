import os

if os.name == "nt" and "HIP_PATH" in os.environ:
    os.add_dll_directory(os.path.join(os.environ["HIP_PATH"], "bin"))
