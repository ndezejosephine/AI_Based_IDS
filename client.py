import socket
import pandas as pd

HOST = "127.0.0.1"
PORT = 5050

df_test = pd.read_csv("KDDTest.csv")

X_test = df_test.drop(columns=["label", "attack_type"])

sample_index = 2
sample = X_test.iloc[sample_index].values

sample_str = ",".join(map(str, sample))

print(f"[CLIENT] Sending sample row #{sample_index} to IDS server...")

client_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
client_socket.connect((HOST, PORT))

client_socket.send(sample_str.encode())

prediction = client_socket.recv(1024).decode()
print(f"[CLIENT] Prediction from server: {prediction}")

client_socket.close()
print("[CLIENT] Connection closed.")
