import os

def unificar_nombres(base_path):
    clases = ['cc', 'af'] # Ajusta según el nombre real de tus carpetas
    
    for carpeta in clases:
        ruta_clase = os.path.join(base_path, carpeta)
        print(ruta_clase)
        if not os.path.exists(ruta_clase): continue
            
        archivos = [f for f in os.listdir(ruta_clase) if f.endswith(('.jpg', '.png', '.jpeg'))]
        archivos.sort() # Ordenar para mantener consistencia
        
        for idx, archivo in enumerate(archivos, start=1):
            ext = os.path.splitext(archivo)[1]
            nuevo_nombre = f"{carpeta}_{idx:03d}{ext}"
            os.rename(os.path.join(ruta_clase, archivo), os.path.join(ruta_clase, nuevo_nombre))
            
unificar_nombres('data/raw')