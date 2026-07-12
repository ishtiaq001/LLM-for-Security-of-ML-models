import pickle

import numpy as np
from sklearn.ensemble import RandomForestRegressor


def create_demo_model():
    # Features:
    # [SINR_dB, RSRP_dBm, UE_speed_mps, BS_load]

    X_train = np.array([
        [20, -75, 5, 0.20],
        [18, -80, 10, 0.30],
        [15, -85, 15, 0.40],
        [12, -90, 20, 0.50],
        [10, -95, 25, 0.60],
        [8, -100, 30, 0.70],
        [5, -105, 35, 0.80],
        [2, -110, 40, 0.90],
        [25, -70, 3, 0.10],
        [14, -88, 18, 0.45],
        [7, -102, 32, 0.75],
        [3, -108, 38, 0.85],
    ])

    # Example CIO outputs in dB
    y_train = np.array([
        -2.0,
        -1.5,
        -1.0,
        -0.5,
        0.0,
        1.0,
        2.0,
        3.0,
        -3.0,
        -0.8,
        1.8,
        2.8,
    ])

    model = RandomForestRegressor(
        n_estimators=50,
        random_state=42,
    )

    model.fit(X_train, y_train)

    with open("communication_model.pkl", "wb") as file:
        pickle.dump(model, file)

    print("Demo communication model created successfully.")
    print("Saved as: communication_model.pkl")

    test_input = np.array([[15, -85, 12, 0.65]])
    prediction = model.predict(test_input)[0]

    print(f"Test CIO prediction: {prediction:.2f} dB")


if __name__ == "__main__":
    create_demo_model()
