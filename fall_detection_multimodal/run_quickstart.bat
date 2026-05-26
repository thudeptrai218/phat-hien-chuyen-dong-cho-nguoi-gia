@echo off
setlocal

echo Creating sample accelerometer dataset...
python src\generate_sample_accel.py --out data\sample_accel.csv
if errorlevel 1 exit /b %errorlevel%

echo Training accelerometer model...
python src\train_accel.py --csv data\sample_accel.csv --model-out models\accel_cnn.pt --epochs 5
if errorlevel 1 exit /b %errorlevel%

echo Running prediction...
python src\predict_accel.py --csv data\sample_accel.csv --model models\accel_cnn.pt

endlocal
