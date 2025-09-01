# Computervisie project tree detection

# Installing the model

![Download model](https://drive.google.com/file/d/108tORWyD2BFFfO5kYim9jP0wIVNcw0OJ/view)

Place in `modules/tree_detection`

Install https://pytorch.org/ (Cuda recommended)
+ detectron2 (pre compiled modified windows version in project root)

# Tessearct

Tesseract is used for OCR. Install it and add it to your PATH.


# Entrypoints

main.py => Main entrypoint for the project
RESULT_FROM_CSV.py => Entrypoint to generate 3D plot from raw data exported from model
can be tweaked to visualise what you want

CSV's and pre ran 3D plots are provided in csvbackup folder

# videos

https://youtu.be/j1rcEaMRTMQ westbound
https://youtu.be/zadUWoVbrwc eastbound

https://youtu.be/aPTLFlXYkOk westbound summer
https://youtu.be/WnOanfJM_JE eastbound summer
