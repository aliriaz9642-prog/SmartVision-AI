"""
System Test Script - Verify all components are working correctly
"""

import sys
import importlib

def test_imports():
    """Test if all required modules can be imported"""
    print("Testing module imports...")
    
    modules = [
        'cv2',
        'numpy',
        'ultralytics',
        'torch',
        'deepface',
        'pyttsx3',
        'pandas'
    ]
    
    failed = []
    
    for module in modules:
        try:
            importlib.import_module(module)
            print(f"  ✓ {module}")
        except ImportError as e:
            print(f"  ✗ {module} - {e}")
            failed.append(module)
    
    if failed:
        print(f"\nFailed to import: {', '.join(failed)}")
        print("Please install missing packages: pip install -r requirements.txt")
        return False
    
    print("\nAll modules imported successfully!")
    return True

def test_camera():
    """Test camera availability"""
    print("\nTesting camera...")
    try:
        import cv2
        cap = cv2.VideoCapture(0)
        if cap.isOpened():
            ret, frame = cap.read()
            cap.release()
            if ret:
                print("  ✓ Camera is working")
                return True
            else:
                print("  ✗ Camera opened but cannot read frames")
                return False
        else:
            print("  ✗ Cannot open camera")
            return False
    except Exception as e:
        print(f"  ✗ Camera test failed: {e}")
        return False

def test_gpu():
    """Test GPU availability"""
    print("\nTesting GPU...")
    try:
        import torch
        if torch.cuda.is_available():
            print(f"  ✓ GPU available: {torch.cuda.get_device_name(0)}")
            print(f"    CUDA version: {torch.version.cuda}")
            return True
        else:
            print("  ⚠ GPU not available, will use CPU")
            return False
    except Exception as e:
        print(f"  ✗ GPU test failed: {e}")
        return False

def test_models():
    """Test model loading"""
    print("\nTesting model loading...")
    try:
        from ultralytics import YOLO
        print("  Loading YOLOv8 nano model (this may take a moment)...")
        model = YOLO('yolov8n.pt')
        print("  ✓ YOLOv8 model loaded successfully")
        return True
    except Exception as e:
        print(f"  ✗ Model loading failed: {e}")
        return False

def main():
    """Run all tests"""
    print("=" * 60)
    print("Open Vision Object Detection System - System Test")
    print("=" * 60)
    
    results = []
    
    # Test imports
    results.append(("Module Imports", test_imports()))
    
    # Test camera
    results.append(("Camera", test_camera()))
    
    # Test GPU
    results.append(("GPU", test_gpu()))
    
    # Test models
    results.append(("Model Loading", test_models()))
    
    # Summary
    print("\n" + "=" * 60)
    print("Test Summary")
    print("=" * 60)
    
    for test_name, result in results:
        status = "PASS" if result else "FAIL"
        symbol = "✓" if result else "✗"
        print(f"{symbol} {test_name}: {status}")
    
    all_passed = all(result for _, result in results)
    
    if all_passed:
        print("\n✓ All tests passed! System is ready to use.")
        print("Run 'python main.py' to start the detection system.")
    else:
        print("\n✗ Some tests failed. Please fix the issues above.")
        sys.exit(1)

if __name__ == "__main__":
    main()
