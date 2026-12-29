"""RTB's stand-in for OpenCV: stretch_body and hello_helpers import it at their top, and use it only to open a USB camera
themselves or to crop a picture, which nothing on this robot does. Ubuntu's own (python3-opencv) is 164 MB of packages."""


def __getattr__(name: str):
    raise AttributeError(f"cv2.{name}: OpenCV isn't on this robot's computer (RTB's stand-in)")
