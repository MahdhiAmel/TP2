from PyQt5 import QtWidgets, uic, QtGui
from PyQt5.QtWidgets import QFileDialog
from PyQt5.QtGui import QPixmap
import cv2
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import random

qtcreator_file = "design.ui"
Ui_MainWindow, QtBaseClass = uic.loadUiType(qtcreator_file)


class DesignWindow(QtWidgets.QMainWindow, Ui_MainWindow):
    def __init__(self):
        super(DesignWindow, self).__init__()
        self.setupUi(self)


        self.gray_image = None


        self.Browse.clicked.connect(self.get_image)
        self.Apply.clicked.connect(self.show_ImgHistEqualized)
        self.Validate_1.clicked.connect(self.show_ImgThresholding)
        self.Validate_2.clicked.connect(self.show_ImgFiltered)
        self.Validate_3.clicked.connect(self.show_ImgAugmented)


    def makeFigure(self, widget, image_path):
        """Charge une image depuis image_path et l'affiche dans le widget QLabel."""
        pixmap = QPixmap(image_path)
        widget.setPixmap(
            pixmap.scaled(widget.width(), widget.height(),
                          aspectRatioMode=1)  # Qt.KeepAspectRatio = 1
        )


    def get_image(self):
        """Ouvre un explorateur de fichiers, charge l'image et affiche
        sa version en niveaux de gris ainsi que son histogramme."""
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Sélectionner une image", "",
            "Images (*.jpg *.jpeg *.png)"
        )
        if not file_path:
            return


        image = cv2.imread(file_path)
        self.gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


        cv2.imwrite("gray_image.png", self.gray_image)


        self.makeFigure(self.OriginalImg, "gray_image.png")


        self.show_HistOriginal()

    def show_HistOriginal(self):
        """Calcule, enregistre et affiche l'histogramme de l'image originale."""
        if self.gray_image is None:
            return

        hist = cv2.calcHist([self.gray_image], [0], None, [256], [0, 256])

        plt.figure(figsize=(5, 2))
        plt.title("Original Histogram")
        plt.plot(hist, color='steelblue')
        plt.xlim([0, 256])
        plt.tight_layout()
        plt.savefig("Original_Histogram.png", dpi=80)
        plt.close()

        self.makeFigure(self.OriginalHist, "Original_Histogram.png")

    def show_ImgHistEqualized(self):

        if self.gray_image is None:
            QtWidgets.QMessageBox.warning(self, "Attention",
                                          "Veuillez d'abord charger une image.")
            return


        equalized = cv2.equalizeHist(self.gray_image)


        cv2.imwrite("Equalized_Image.png", equalized)
        self.makeFigure(self.EqualizedImg, "Equalized_Image.png")


        hist_eq = cv2.calcHist([equalized], [0], None, [256], [0, 256])

        plt.figure(figsize=(5, 2))
        plt.title("Equalized Histogram")
        plt.plot(hist_eq, color='steelblue')
        plt.xlim([0, 256])
        plt.tight_layout()
        plt.savefig("Equalized_Histogram.png", dpi=80)
        plt.close()

        self.makeFigure(self.EqualizedHist, "Equalized_Histogram.png")


    def show_ImgThresholding(self):
        """Applique le seuillage choisi (binaire ou Otsu) et affiche le résultat."""
        if self.gray_image is None:
            QtWidgets.QMessageBox.warning(self, "Attention",
                                          "Veuillez d'abord charger une image.")
            return

        if self.Binary.isChecked():
            _, result = cv2.threshold(self.gray_image, 120, 255, cv2.THRESH_BINARY)
        elif self.Otsu.isChecked():
            _, result = cv2.threshold(self.gray_image, 0, 255,
                                      cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        else:
            QtWidgets.QMessageBox.warning(self, "Attention",
                                          "Veuillez sélectionner une méthode de seuillage.")
            return

        cv2.imwrite("Thresholding_Image.png", result)
        self.makeFigure(self.ThresholdingImg, "Thresholding_Image.png")


    def show_ImgFiltered(self):
        """Applique le filtre choisi (Gaussien, Moyenneur ou Médian) et affiche le résultat."""
        if self.gray_image is None:
            QtWidgets.QMessageBox.warning(self, "Attention",
                                          "Veuillez d'abord charger une image.")
            return

        if self.Gaussian.isChecked():
            result = cv2.GaussianBlur(self.gray_image, (15, 15), 10)
        elif self.Mean.isChecked():
            result = cv2.blur(self.gray_image, (11, 11))
        elif self.Median.isChecked():
            result = cv2.medianBlur(self.gray_image, 13)
        else:
            QtWidgets.QMessageBox.warning(self, "Attention",
                                          "Veuillez sélectionner un type de filtre.")
            return

        cv2.imwrite("Filtered_Image.png", result)
        self.makeFigure(self.FilteredImg, "Filtered_Image.png")


    def show_ImgAugmented(self):
        """Applique l'opération géométrique choisie (Rotation, Extraction ou Zoom)
        et affiche le résultat."""
        if self.gray_image is None:
            QtWidgets.QMessageBox.warning(self, "Attention",
                                          "Veuillez d'abord charger une image.")
            return

        h, w = self.gray_image.shape[:2]

        if self.Rotation.isChecked():
            centre = (w // 2, h // 2)
            M = cv2.getRotationMatrix2D(centre, 45, 1.0)
            result = cv2.warpAffine(self.gray_image, M, (w, h))

        elif self.Cropping.isChecked():
            result = self.gray_image[0:h // 2, 0:w // 2]

        elif self.Zoom.isChecked():

            s = random.uniform(1.5, 4.0)
            new_w = int(w * s)
            new_h = int(h * s)
            enlarged = cv2.resize(self.gray_image, (new_w, new_h),
                                  interpolation=cv2.INTER_CUBIC)

            start_y = (new_h - h) // 2
            start_x = (new_w - w) // 2
            result = enlarged[start_y:start_y + h, start_x:start_x + w]

        else:
            QtWidgets.QMessageBox.warning(self, "Attention",
                                          "Veuillez sélectionner une opération géométrique.")
            return

        cv2.imwrite("Augmented_Image.png", result)
        self.makeFigure(self.AugmentedImg, "Augmented_Image.png")



if __name__ == "__main__":
    app = QtWidgets.QApplication(sys.argv)
    window = DesignWindow()
    window.show()
    sys.exit(app.exec_())