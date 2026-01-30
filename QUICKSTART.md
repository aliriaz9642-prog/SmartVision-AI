# Quick Start Guide

## Installation (5 minutes)

### Step 1: Install Python Dependencies

```bash
pip install -r requirements.txt
```

**Note**: This will install:
- OpenCV for camera and image processing
- Ultralytics YOLOv8 for object detection
- PyTorch for deep learning
- DeepFace for human analysis
- Other supporting libraries

### Step 2: Verify System

Run the test script to verify everything is set up correctly:

```bash
python test_system.py
```

This will check:
- ✓ All required modules are installed
- ✓ Camera is accessible
- ✓ GPU is available (if applicable)
- ✓ Models can be loaded

### Step 3: Run the System

```bash
python main.py
```

The system will:
1. Initialize camera
2. Download YOLOv8 model (first time only)
3. Start real-time detection

## First Run Checklist

- [ ] Camera is connected and accessible
- [ ] Python 3.8+ is installed
- [ ] All dependencies are installed
- [ ] Test script passes all checks
- [ ] System runs without errors

## Common First-Run Issues

### Issue: "No module named 'ultralytics'"
**Solution**: `pip install ultralytics`

### Issue: "Camera not found"
**Solution**: 
- Check camera index in `config.py` (try 0, 1, 2)
- Ensure no other app is using the camera
- On Linux: check camera permissions

### Issue: "CUDA out of memory"
**Solution**: 
- Use smaller model (change `MODEL_SIZE = 'n'` in `config.py`)
- Reduce camera resolution
- Close other GPU applications

### Issue: "Voice not working"
**Solution**:
- Windows: Should work out of the box
- Linux: Install `espeak`: `sudo apt-get install espeak`
- macOS: Install `say` command (usually pre-installed)

## Basic Usage

### Controls

- **'q'**: Quit application
- **'s'**: Show statistics
- **Spacebar**: Pause/resume

### What to Expect

1. **Camera window opens** showing live feed
2. **Objects are detected** with bounding boxes and labels
3. **People are analyzed** (age, gender, emotion) - may take a moment
4. **Voice announcements** occur periodically
5. **Data is logged** to `logs/` directory

## Configuration Quick Reference

Edit `config.py` for common customizations:

```python
# Use smaller/faster model
MODEL_SIZE = 'n'  # Options: 'n', 's', 'm', 'l', 'x'

# Adjust detection sensitivity
CONFIDENCE_THRESHOLD = 0.5  # Lower = more detections

# Disable features for better performance
ENABLE_HUMAN_ANALYSIS = False  # Disable human analysis
ENABLE_VOICE_OUTPUT = False    # Disable voice

# Change camera
CAMERA_INDEX = 0  # Try 0, 1, 2, etc.
```

## Performance Tips

### For Better Speed:
- Use `MODEL_SIZE = 'n'` (nano model)
- Set `ENABLE_HUMAN_ANALYSIS = False`
- Reduce camera resolution
- Use GPU if available

### For Better Accuracy:
- Use `MODEL_SIZE = 'l'` or `'x'` (large/xlarge)
- Increase `CONFIDENCE_THRESHOLD = 0.6`
- Ensure good lighting
- Use higher camera resolution

## Next Steps

1. **Customize**: Edit `config.py` for your needs
2. **Analyze Data**: Check `logs/` directory for detection data
3. **Extend**: Read `ARCHITECTURE.md` for extension points
4. **Optimize**: Adjust settings based on your hardware

## Getting Help

1. Check `README.md` for detailed documentation
2. Review `ARCHITECTURE.md` for system design
3. Run `python test_system.py` to diagnose issues
4. Check logs in `logs/` directory for errors

## Example Output

When running successfully, you should see:

```
============================================================
Open Vision Object Detection System
Initializing components...
============================================================
Camera initialized: 1280x720 @ 30.00 FPS
Loading YOLOv8 model: yolov8n.pt on cuda
Model loaded successfully. Classes: 80
Device: cuda

System initialized successfully!
Voice output: Enabled
Human analysis: Enabled
Data logging: Enabled
============================================================

All components initialized successfully!

============================================================
System running. Press 'q' to quit, 's' for statistics
============================================================
```

---

**Ready to detect!** Point your camera at objects and watch the magic happen. 🎯
