"""PyInstaller entrypoint for standalone Windows 11 executable."""

from multiprocessing import freeze_support

from surgipdf.cli import main

if __name__ == "__main__":
    freeze_support()
    main()
