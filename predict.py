import pandas as pd
import pickle

# Load saved model and preprocessing objects
model = pickle.load(open('model.pkl', 'rb'))
scaler = pickle.load(open('scaler.pkl', 'rb'))
le = pickle.load(open('encoder.pkl', 'rb'))

# Numerical columns (must match training)
numerical_cols = [
    'Air temperature [K]',
    'Process temperature [K]',
    'Rotational speed [rpm]',
    'Torque [Nm]',
    'Tool wear [min]'
]

print("\n===== AI4I MACHINE FAILURE PREDICTION SYSTEM =====")

while True:
    print("\nEnter machine details:")

    try:
        # User input
        type_input = input("Type (L / M / H): ").upper()
        air_temp = float(input("Air temperature [K]: "))
        process_temp = float(input("Process temperature [K]: "))
        rpm = float(input("Rotational speed [rpm]: "))
        torque = float(input("Torque [Nm]: "))
        tool_wear = float(input("Tool wear [min]: "))

        # Create dataframe
        new_data = pd.DataFrame([{
            'Type': type_input,
            'Air temperature [K]': air_temp,
            'Process temperature [K]': process_temp,
            'Rotational speed [rpm]': rpm,
            'Torque [Nm]': torque,
            'Tool wear [min]': tool_wear
        }])

        # Encode categorical feature
        new_data['Type'] = le.transform(new_data['Type'])

        # Scale numerical features
        new_data[numerical_cols] = scaler.transform(new_data[numerical_cols])

        # Prediction
        prediction = model.predict(new_data)
        probability = model.predict_proba(new_data)

        failure_percent = probability[0][1] * 100

        # Output
        print("\n🔄 Processing sensor data...\n")

        print(f"📊 Failure Probability: {failure_percent:.2f}%")

        if prediction[0] == 1:
            print("⚠️ ALERT: MACHINE FAILURE LIKELY!")
        else:
            print("✅ STATUS: MACHINE OPERATING NORMALLY")

    except Exception as e:
        print("❌ Error:", e)

    # Loop control
    choice = input("\nPress Enter to test another machine or type 'q' to quit: ")
    if choice.lower() == 'q':
        print("\nExiting system...")
        break