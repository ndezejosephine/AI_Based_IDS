import socket
import joblib
import numpy as np

model = joblib.load("best_ids_model.pkl")
print("\n[SERVER] Model loaded successfully.")

HOST = "127.0.0.1"   
PORT = 5050          

server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
server_socket.bind((HOST, PORT))      
server_socket.listen(1)               
print(f"[SERVER] Listening on {HOST}:{PORT} ...")

while True:
    conn, addr = server_socket.accept()           
    print(f"[SERVER] Connected by {addr}")

    data = conn.recv(8192)  
    if not data:            
        conn.close()
        continue

    data_str = data.decode()                    
    features = np.fromstring(data_str, sep=",").reshape(1, -1)  

    prediction = model.predict(features)[0]     

    if prediction == 0:
        result = "0: normal"
    else:
        result = "1: attack"

    print(f"\n[SERVER] Prediction: {result}")
    conn.send(result.encode())                  
    conn.close()
    print("\n[SERVER] Connection closed.\n")