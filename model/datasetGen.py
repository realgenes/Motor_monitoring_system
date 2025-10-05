import pandas as pd
import numpy as np

np.random.seed(42)

def generate_motor_data():
    """
    Generate synthetic motor data with different fault types
    """
    data = []
    
    # 1. Normal Operation - 100 samples
    for _ in range(300):
        current = np.random.uniform(1.5, 5)
        voltage = np.random.uniform(200, 440)
        temperature = np.random.uniform(45, 70)
        speed = np.random.uniform(100, 300)
        data.append([current, voltage, temperature, speed, 'Normal'])
    
    # 2. Overheating Fault - 50 samples
    for _ in range(100):
        current = np.random.uniform(4, 8)
        voltage = np.random.uniform(200, 450)
        temperature = np.random.uniform(90, 150)
        speed = np.random.uniform(80, 250)
        data.append([current, voltage, temperature, speed, 'Overheating'])
    
    # 3. Overcurrent/Overload - 50 samples
    for _ in range(100):
        current = np.random.uniform(8, 15)
        voltage = np.random.uniform(180, 440)
        temperature = np.random.uniform(70, 120)
        speed = np.random.uniform(50, 200)
        data.append([current, voltage, temperature, speed, 'Overcurrent'])
    
    # 4. Undervoltage - 40 samples
    for _ in range(60):
        current = np.random.uniform(0.5, 3)
        voltage = np.random.uniform(10, 100)
        temperature = np.random.uniform(40, 80)
        speed = np.random.uniform(10, 100)
        data.append([current, voltage, temperature, speed, 'Undervoltage'])
    
    # 5. Overvoltage - 30 samples
    for _ in range(60):
        current = np.random.uniform(2, 7)
        voltage = np.random.uniform(480, 600)
        temperature = np.random.uniform(60, 100)
        speed = np.random.uniform(150, 350)
        data.append([current, voltage, temperature, speed, 'Overvoltage'])
    
    # 6. Mechanical/Bearing Fault (vibration, low speed) - 40 samples
    for _ in range(60):
        current = np.random.uniform(1, 6)
        voltage = np.random.uniform(150, 400)
        temperature = np.random.uniform(50, 100)
        speed = np.random.uniform(10, 50)
        data.append([current, voltage, temperature, speed, 'Mechanical_Fault'])
    
    # 7. Critical Overload - 30 samples
    for _ in range(60):
        current = np.random.uniform(10, 15)
        voltage = np.random.uniform(300, 500)
        temperature = np.random.uniform(100, 150)
        speed = np.random.uniform(30, 150)
        data.append([current, voltage, temperature, speed, 'Critical_Overload'])
    
    # 8. Short Circuit Risk - 20 samples
    for _ in range(50):
        current = np.random.uniform(8, 14)
        voltage = np.random.uniform(50, 120)
        temperature = np.random.uniform(80, 130)
        speed = np.random.uniform(20, 100)
        data.append([current, voltage, temperature, speed, 'Short_Circuit'])
    
    return data

# Create DataFrame
print("Generating enhanced motor dataset...")
motor_data = generate_motor_data()
df = pd.DataFrame(motor_data, columns=[
    'Current', 'Voltage', 'Temperature', 'Speed', 'Fault_Type'
])

# Shuffle the dataset
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

# Save to CSV
df.to_csv('Enhanced_Motor_Dataset.csv', index=False)

print("\n✓ Enhanced dataset created successfully!")
print(f"\nTotal samples: {len(df)}")
print("\nFault Type Distribution:")
print(df['Fault_Type'].value_counts().sort_index())

print("\nSample data from each fault type:")
for fault_type in df['Fault_Type'].unique():
    print(f"\n{fault_type}:")
    print(df[df['Fault_Type'] == fault_type].head(2))

print("\nDataset saved as 'Enhanced_Motor_Dataset.csv'")