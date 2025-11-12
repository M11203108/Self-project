from pydrake.all import StartMeshcat
meshcat = StartMeshcat()     # 會自動開瀏覽器（或在終端列出一個 http://127.0.0.1:7000 的網址）
print("Meshcat URL:", meshcat.web_url())
input("Meshcat opened. Press Enter to exit.")
