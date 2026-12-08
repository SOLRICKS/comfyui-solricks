@echo off
setlocal EnableExtensions
pushd "%~dp0" || exit /b 1
chcp 65001 > nul
title Resume DLAA / Texture Training

REM Settings: use dlaa or texture, and match the original training options.
SET "PYTHON_EXECUTABLE=python"
SET "MODEL=dlaa"
SET "DATASET_PATH=dataset"
SET "EPOCHS=120"
SET "BATCH_SIZE=8"
SET "PATCH_SIZE=192"
SET "LEARNING_RATE=1e-4"
SET "WORKERS=4"
SET "USE_AMP=true"

IF /I "%MODEL%"=="dlaa" (
    SET "SCRIPT_PATH=Trainer_DLAA.py"
    SET "OUT_DIR=runs\dlaa"
) ELSE IF /I "%MODEL%"=="texture" (
    SET "SCRIPT_PATH=Trainer_Texture.py"
    SET "OUT_DIR=runs\texture"
) ELSE (
    echo Invalid MODEL. Use dlaa or texture.
    SET "TRAIN_EXIT=1"
    GOTO end
)

SET "RESUME_PATH=%OUT_DIR%\checkpoints\last.pth"
REM For an older checkpoint, set OUT_DIR to a fresh directory and RESUME_PATH to the old checkpoint.

IF NOT EXIST "%RESUME_PATH%" (
    echo Checkpoint not found: "%RESUME_PATH%"
    SET "TRAIN_EXIT=1"
    GOTO end
)

IF /I "%USE_AMP%"=="true" (
    SET "AMP_ARG=--amp"
) ELSE (
    SET "AMP_ARG=--no-amp"
)

echo Resuming %MODEL% training...
echo Script: %SCRIPT_PATH%
echo Dataset: %DATASET_PATH%
echo Output: %OUT_DIR%
echo Checkpoint: %RESUME_PATH%

"%PYTHON_EXECUTABLE%" "%SCRIPT_PATH%" ^
    --dataset "%DATASET_PATH%" ^
    --out-dir "%OUT_DIR%" ^
    --epochs %EPOCHS% ^
    --batch-size %BATCH_SIZE% ^
    --patch-size %PATCH_SIZE% ^
    --lr %LEARNING_RATE% ^
    --workers %WORKERS% ^
    %AMP_ARG% ^
    --resume "%RESUME_PATH%"

SET "TRAIN_EXIT=%ERRORLEVEL%"

:end
pause
popd
endlocal & exit /b %TRAIN_EXIT%
