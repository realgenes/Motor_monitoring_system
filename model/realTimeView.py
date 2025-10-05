import joblib
import numpy as np
import json
from datetime import datetime

# Load trained models
model = joblib.load('multiclass_motor_fault_model.pkl')
scaler = joblib.load('multiclass_scaler.pkl')
label_encoder = joblib.load('multiclass_label_encoder.pkl')

# Load metadata
with open('model_metadata.json', 'r') as f:
    metadata = json.load(f)

print("="*70)
print(" MOTOR FAULT DETECTION SYSTEM")
print("="*70)
print(f"\nModel: {metadata['model_type']}")
print(f"Accuracy: {metadata['accuracy']*100:.2f}%")
print(f"\nDetectable Fault Types:")
for i, fault in enumerate(metadata['fault_types'], 1):
    print(f"  {i}. {fault}")
print("="*70)

def predict_motor_fault(current, voltage, temperature, speed, verbose=True):
    """
    Predict motor fault type from sensor readings
    
    Args:
        current: Motor current (Amperes)
        voltage: Motor voltage (Volts)
        temperature: Motor temperature (Celsius)
        speed: Motor speed (RPM)
        verbose: Print detailed output
    
    Returns:
        dict: Prediction results
    """
    # Prepare input
    input_data = np.array([[current, voltage, temperature, speed]])
    
    # Scale input
    input_scaled = scaler.transform(input_data)
    
    # Predict
    prediction = model.predict(input_scaled)
    prediction_proba = model.predict_proba(input_scaled)
    
    # Get fault type and confidence
    fault_type = label_encoder.inverse_transform(prediction)[0]
    confidence = prediction_proba[0][prediction[0]] * 100
    
    # Get all probabilities
    probabilities = {
        label: float(prob * 100)
        for label, prob in zip(label_encoder.classes_, prediction_proba[0])
    }
    
    # Sort probabilities
    sorted_probs = sorted(probabilities.items(), key=lambda x: x[1], reverse=True)
    
    result = {
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'sensor_data': {
            'current': current,
            'voltage': voltage,
            'temperature': temperature,
            'speed': speed
        },
        'prediction': {
            'fault_type': fault_type,
            'confidence': round(confidence, 2),
            'is_normal': fault_type == 'Normal',
            'severity': get_severity(fault_type)
        },
        'probabilities': probabilities,
        'top_3_predictions': [
            {'fault': fault, 'probability': round(prob, 2)}
            for fault, prob in sorted_probs[:3]
        ]
    }
    
    if verbose:
        print_prediction_report(result)
    
    return result

def get_severity(fault_type):
    """Get severity level of fault"""
    severity_map = {
        'Normal': 'SAFE',
        'Overheating': 'HIGH',
        'Overcurrent': 'HIGH',
        'Undervoltage': 'MEDIUM',
        'Overvoltage': 'MEDIUM',
        'Mechanical_Fault': 'HIGH',
        'Critical_Overload': 'CRITICAL',
        'Short_Circuit': 'CRITICAL'
    }
    return severity_map.get(fault_type, 'UNKNOWN')

def print_prediction_report(result):
    """Print formatted prediction report"""
    print("\n" + "="*70)
    print(f" PREDICTION REPORT - {result['timestamp']}")
    print("="*70)
    
    print("\n📊 SENSOR READINGS:")
    print(f"  • Current:      {result['sensor_data']['current']} A")
    print(f"  • Voltage:      {result['sensor_data']['voltage']} V")
    print(f"  • Temperature:  {result['sensor_data']['temperature']} °C")
    print(f"  • Speed:        {result['sensor_data']['speed']} RPM")
    
    print("\n🔍 PREDICTION:")
    pred = result['prediction']
    severity_icons = {
        'SAFE': '✅',
        'MEDIUM': '⚠️',
        'HIGH': '🔴',
        'CRITICAL': '🚨'
    }
    icon = severity_icons.get(pred['severity'], '❓')
    
    print(f"  {icon} Fault Type:  {pred['fault_type']}")
    print(f"  • Confidence:   {pred['confidence']}%")
    print(f"  • Severity:     {pred['severity']}")
    print(f"  • Status:       {'NORMAL OPERATION' if pred['is_normal'] else 'FAULT DETECTED'}")
    
    print("\n📈 TOP 3 PREDICTIONS:")
    for i, pred_item in enumerate(result['top_3_predictions'], 1):
        bar_length = int(pred_item['probability'] / 2)
        bar = '█' * bar_length
        print(f"  {i}. {pred_item['fault']:20s} {bar} {pred_item['probability']:6.2f}%")
    
    print("\n" + "="*70)

# Example predictions
if __name__ == "__main__":
    print("\n🧪 TESTING WITH SAMPLE DATA\n")
    
    test_cases = [
        {
            'name': 'Normal Operation',
            'data': [3, 350, 60, 200]
        },
        {
            'name': 'Overheating Condition',
            'data': [5, 400, 120, 180]
        },
        {
            'name': 'Overcurrent Fault',
            'data': [12, 380, 85, 150]
        },
        {
            'name': 'Undervoltage Fault',
            'data': [2, 50, 65, 40]
        },
        {
            'name': 'Mechanical Fault',
            'data': [3, 300, 75, 25]
        },
        {
            'name': 'Critical Overload',
            'data': [13, 450, 135, 100]
        }
    ]
    
    for i, test in enumerate(test_cases, 1):
        print(f"\n{'='*70}")
        print(f" TEST CASE {i}: {test['name']}")
        print(f"{'='*70}")
        result = predict_motor_fault(*test['data'])
        
        if i < len(test_cases):
            input("\nPress Enter for next test case...")
    
    print("\n\n✅ All tests completed!")