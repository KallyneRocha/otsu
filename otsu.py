import numpy as np
import cv2
import matplotlib.pyplot as plt

# 1)media_global(hist_norm) => retorna média global do histograma
def media_global(hist_norm):
    media = 0
    for i in range(256):
        media += (i+1) * hist_norm[i]
    return media - 1

# 2)media_classes(hist_norm,t) => retorna média das duas classes considerando o limiar t
def media_classes(hist_norm, t):
    media_1 = 0
    sum_prob_1 = 0
    for i in range(t):
        media_1 += (i+1) * hist_norm[i]
        sum_prob_1 += hist_norm[i]
    
    if sum_prob_1 > 0:
        media_1 /= sum_prob_1

    media_2 = 0
    sum_prob_2 = 0
    for i in range(t, 256):
        media_2 += (i+1) * hist_norm[i]
        sum_prob_2 += hist_norm[i]

    if sum_prob_2 > 0:
        media_2 /= sum_prob_2
    
    return media_1 - 1, media_2 - 1

# 3)prob(hist_norm,t) => retorna as probabilidades das duas classes considerando o limiar t
def prob(hist_norm, t):
    p1 = 0
    p2 = 0
    for i in range(t):
        p1 += hist_norm[i]
    
    for i in range(t, 256):
        p2 += hist_norm[i]
    
    return p1, p2

# Calculando o limiar ótimo de Otsu
def otsu_threshold(hist_norm):
    # Calcular média global
    mg = media_global(hist_norm)
    
    # Inicializar variáveis para encontrar o limiar ótimo
    th_otimo = 0
    max_var = -1
    
    # Percorrer todos os limiares possíveis
    for th in range(256):
        p1, p2 = prob(hist_norm, th)
        m1, m2 = media_classes(hist_norm, th)
        
        # Calcular a variância entre as classes
        var = p1 * ((m1 - mg) ** 2) + p2 * ((m2 - mg) ** 2)
        
        # Se a variância for maior que a máxima anterior, atualizar o limiar ótimo
        if var > max_var:
            max_var = var
            th_otimo = th
    
    return th_otimo

# Binarizar a imagem com o limiar de Otsu
def binarizar_com_otimo(img):
    # Converter para tons de cinza
    img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Calcular histograma normalizado
    hist = cv2.calcHist([img_gray], [0], None, [256], [0, 256])
    hist_norm = hist.ravel() / hist.sum()
    
    th_otimo = otsu_threshold(hist_norm)
    
    _, img_bw = cv2.threshold(img_gray, th_otimo, 255, cv2.THRESH_BINARY)
    
    return img_bw, th_otimo, img_gray

# Função para plotar histograma de uma imagem
def plotar_histograma_imagem(img_gray, titulo):
    hist = cv2.calcHist([img_gray], [0], None, [256], [0, 256])
    plt.figure()
    plt.title(titulo)
    plt.xlabel("Níveis de intensidade")
    plt.ylabel("Número de pixels")
    plt.plot(hist)
    plt.xlim([0, 256])
    plt.show()

# --- Testes com histogramas fictícios ---
# Histograma fictício em que a separação funciona
def histograma_ficticio_1():
    hist = np.zeros(256)
    hist[50:100] = 1    # Classe 1 (valores baixos)
    hist[200:250] = 1   # Classe 2 (valores altos)
    return hist

def plotar_histograma(hist, titulo='Histograma Fictício'):
    plt.plot(hist)
    plt.title(titulo)
    plt.show()

# Testando com histograma fictício 1
def testar_histograma_ficticio_1():
    hist_ficticio = histograma_ficticio_1()
    plotar_histograma(hist_ficticio, "Histograma Fictício 1 - Separação clara")

    # Calcular limiar ótimo de Otsu
    th_otimo = otsu_threshold(hist_ficticio)
    print(f"Limiar ótimo calculado: {th_otimo}")

# Histograma fictício em que a separação não funciona
def histograma_ficticio_2():
    # Histograma com sobreposição de classes
    hist = np.zeros(256)
    hist[200:250] = 0.9  # Classe dominante (90%)
    hist[50:80] = 0.1    # Classe minoritária (10%) 
    return hist

# Testando com histograma fictício 2
def testar_histograma_ficticio_2():
    hist_ficticio_2 = histograma_ficticio_2()
    plotar_histograma(hist_ficticio_2, "Histograma Fictício 2 - Separação difícil")
    
    # Calcular limiar ótimo de Otsu
    th_otimo_2 = otsu_threshold(hist_ficticio_2)
    print(f"Limiar ótimo calculado: {th_otimo_2}")

# --- Código Principal ---
if __name__ == "__main__":
    
    # Testando com histogramas fictícios
    testar_histograma_ficticio_1()  # Histograma que deve separar
    testar_histograma_ficticio_2()  # Histograma que não deve separar

    # Teste com imagem real que funciona
    img = cv2.imread('imagens/mariecurie.png')
    if img is None:
        print("Erro ao carregar a imagem mariecurie.png")
    else:
        # Mostrar imagem original
        cv2.imshow('Imagem Original - Marie Curie', img)
        
        # Converter para tons de cinza e mostrar histograma
        img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        plotar_histograma_imagem(img_gray, "Histograma - Marie Curie")
        
        # Binarizar e mostrar resultado
        img_bw, th_otimo, _ = binarizar_com_otimo(img)
        cv2.imwrite('imagens/imagem_1_binarizada_otsu.bmp', img_bw)
        cv2.imshow('Imagem Binarizada que funciona', img_bw)
        print(f'Limiar ótimo: {th_otimo}')

    # Teste com imagem real que não funciona
    img = cv2.imread('imagens/livro.png')
    if img is None:
        print("Erro ao carregar a imagem livro.png")
    else:
        # Mostrar imagem original
        cv2.imshow('Imagem Original - Livro', img)
        
        # Converter para tons de cinza e mostrar histograma
        img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        plotar_histograma_imagem(img_gray, "Histograma - Livro")
        
        # Binarizar e mostrar resultado
        img_bw, th_otimo, _ = binarizar_com_otimo(img)
        cv2.imwrite('imagens/imagem_2_binarizada_otsu.bmp', img_bw)
        cv2.imshow('Imagem Binarizada que não funciona', img_bw)
        print(f'Limiar ótimo: {th_otimo}')

    cv2.waitKey(0)
    cv2.destroyAllWindows()