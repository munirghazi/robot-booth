"""
Entry point for the "Robot of Albirr in North Makkah" GUI.
"""
import sys

from booth_gui import BoothGUI, QApplication, PYQT_VERSION


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("Robot of Albirr - North Makkah")
    
    window = BoothGUI(
        window_title="🤖 جمعية البر الخيرية بشمال مكة",
        header_text="🤖 جمعية البر الخيرية بشمال مكة",
        subtitle_text="مرخصة من وزارة الموارد البشرية والتنمية الاجتماعية برقم (700)",
        recommendations_title="💝 فرص التبرع",
        website_url="https://birnmakkah.sa/"
    )
    window.show()
    
    sys.exit(app.exec() if PYQT_VERSION == 6 else app.exec_())


if __name__ == "__main__":
    main()
