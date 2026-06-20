import sys

import pyuac
from PyQt5.QtWidgets import QApplication

from ui.main_window import VideoWindow


if __name__ == "__main__":
    if not pyuac.isUserAdmin():
        pyuac.runAsAdmin()
        sys.exit(0)

    app = QApplication(sys.argv)
    window = VideoWindow()
    window.show()
    sys.exit(app.exec_())
