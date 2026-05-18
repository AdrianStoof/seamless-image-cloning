import numpy as np
from skimage import io
import scipy as scy
import matplotlib.pyplot as plt
from scipy.sparse import diags

#Funktion, für Diagonale der Matrix für Rand/Inneres
def Diagonalmatrix_für_Rand_Ineeres(n,m):
    Anfang_Ende = np.zeros(n)
    Mittelelemente = np.ones(n)
    Mittelelemente[0] = 0
    Mittelelemente[-1] = 0
    Mittel_Groß = np.tile(Mittelelemente,m-2)
    Diagonale = np.concatenate((Anfang_Ende,Mittel_Groß,Anfang_Ende),axis = 0)
    return Diagonale
#Funktion, die die Matrix für Inneres/Rand erstellt
def Inneres_Rand(n,m):
    Inneres_Diagonale = Diagonalmatrix_für_Rand_Ineeres(n,m)
    Rand_Diagonale = [1-i for i in Inneres_Diagonale]
    return diags(Inneres_Diagonale), diags(Rand_Diagonale)
#Funktion zum bestimmen des Kroeneckerprodukts
def kroeneckerprodukt(A,B):
    return scy.sparse.kron(A,B)
#Funktion, die Einheitsmatrix der Größe nxn erstellt
def I_n(n):
    return scy.sparse.csr_matrix(np.eye(n))
#Funktion, die die (D_n)^2 Matrix erstellt
def D_n2(n):
    A = np.zeros((n,n))
    np.fill_diagonal(A,-2), np.fill_diagonal(A[:,1:],1),np.fill_diagonal(A[1:,:],1)
    A = scy.sparse.csr_matrix(A)
    return A
#Funktion, die die (D_n)^r Matrix erstellt
def D_rn(n):
    A=np.zeros((n,n))
    np.fill_diagonal(A,1), np.fill_diagonal(A[1:,:],-1)
    return scy.sparse.csr_matrix(A)
#Funktion, die die (D_n)^v Matrix erstellt
def D_vn(n):
    A=np.zeros((n,n))
    np.fill_diagonal(A,-1), np.fill_diagonal(A[:,1:],1)
    return scy.sparse.csr_matrix(A)
#Funktion, die den Laplaceoperator zeigt
def Laplace_Operator(n,m):
    In = I_n(n)
    Im = I_n(m)
    Dn2 = D_n2(n)
    Dm2 = D_n2(m)
    L = kroeneckerprodukt(Im,Dn2) + kroeneckerprodukt(Dm2,In)
    return scy.sparse.csr_matrix(L)
#Diese Funktion zeigt das Bild an
def Bild_Zeigen(Hintergrundbild, Einzusetzendes_Bild, Koordinate, div = False):
    a = io.imread(Hintergrundbild)
    b = io.imread(Einzusetzendes_Bild)
    Neues_Bild = Neu_Einfügen(a,b,Koordinate,div)
    io.imshow(Neues_Bild)
    return io.show()
#Zeigen, des Laplaceoperators
def Laplace_Operator_Zeigen(n,m):
    L = Laplace_Operator(n,m)
    plt.spy(L)
    return plt.show()
#Funktion,die Gradienten eineer Matrix zurückgibt
def Gradient(Bild):
    n, m = Bild.shape
    Grad0 = D_vn(n) @ Bild
    Grad1 = Bild @ (np.transpose(D_vn(m)))
    Grad = np.stack((Grad0,Grad1), axis = -1)
    return Grad
# Funktion, die für einzelne Farbkanäle das neue innere zurückgibt
def seamless_cloning_ein_Farbkanal(Hintergrund,Kleines_Bild,Koordinate):
    Größe_kleines_Bild = Kleines_Bild.shape
    Inneres, Rand = Inneres_Rand(Größe_kleines_Bild[0],Größe_kleines_Bild[1])
    Hintergrund_inneres = Hintergrund[Koordinate[1]: Koordinate[1] + Größe_kleines_Bild[0], Koordinate[0]: Koordinate[0] + Größe_kleines_Bild[1]]
    Hintergrund_Inneres_vec = Hintergrund_inneres.flatten('F')
    Laplace_Operator_klein = Laplace_Operator(Größe_kleines_Bild[0],Größe_kleines_Bild[1])
    b_zwischen = Laplace_Operator_klein @ Kleines_Bild.flatten('F')
    b = Inneres @ b_zwischen + Rand @ Hintergrund_Inneres_vec
    a = Inneres @ Laplace_Operator_klein + Rand
    Neu_innen_vec = scy.sparse.linalg.cgs(a, b)
    Neu_innen = Neu_innen_vec[0].reshape((Größe_kleines_Bild[0],Größe_kleines_Bild[1]), order='F')
    return np.clip(Neu_innen, a_min=0, a_max=255)
# Funktion, die für einzelne Farbkanäle mit div das neue innere zurückgibt
def seamless_cloning_div(Hintergrund,Kleines_Bild,Koordinate):
    Größe_kleines_Bild = Kleines_Bild.shape
    Gradient_g = Gradient(Kleines_Bild)
    #inneres des Hintergrundes extrahieren
    Hintergrund_inneres = Hintergrund[Koordinate[1]: Koordinate[1] + Größe_kleines_Bild[0], Koordinate[0]: Koordinate[0] + Größe_kleines_Bild[1]]
    Hintergrund_Inneres_vec = Hintergrund_inneres.flatten('F')
    Gradient_f = Gradient(Hintergrund_inneres)
    Norm_f = np.linalg.norm(Gradient_f, axis = -1)
    Norm_g = np.linalg.norm(Gradient_g, axis = -1)
    #Matrix, die 1 hat, falls Norm_f größer, als Norm_g
    Wo_Norm_F_Größer = (Norm_f > Norm_g)
    v = Gradient_g
    v[Wo_Norm_F_Größer] = Gradient_f[Wo_Norm_F_Größer]
    div_v = (D_rn(Größe_kleines_Bild[0]) @ v[:,:,0]) + (v[:,:,1] @ (np.transpose(D_rn(Größe_kleines_Bild[1]))))
    div_v_vec = div_v.flatten('F')
    Inneres, Rand = Inneres_Rand(Größe_kleines_Bild[0],Größe_kleines_Bild[1])
    Laplace_Operator_klein = Laplace_Operator(Größe_kleines_Bild[0],Größe_kleines_Bild[1])
    a = Inneres @ Laplace_Operator_klein + Rand
    b = Inneres @ div_v_vec + Rand @ Hintergrund_Inneres_vec
    Neu_innen_vec = scy.sparse.linalg.cgs(a, b)
    Neu_innen = Neu_innen_vec[0].reshape((Größe_kleines_Bild[0],Größe_kleines_Bild[1]), order='F')
    return np.clip(Neu_innen, a_min=0, a_max=255)
#Einfügen des neuen Ausschnittes in das Hintergrundbildes
def Neu_Einfügen(Hintergrund,Kleines_Bild,Koordinate, div = False):
    Neu_innen = combined(Hintergrund,Kleines_Bild,Koordinate, div)
    Größe_kleines_Bild = Kleines_Bild.shape
    Hintergrund[Koordinate[1]: Koordinate[1] + Größe_kleines_Bild[0], Koordinate[0]: Koordinate[0] + Größe_kleines_Bild[1]] = Neu_innen
    return Hintergrund
#Einfügen des Bildes ohne seamless cloning
def Einfügen_ohne_Semlesscloning(Hintergrund,Kleines_Bild,Koordinate):
    gr = io.imread(Hintergrund)
    kl = io.imread(Kleines_Bild)
    Größe_kleines_Bild = kl.shape
    gr[Koordinate[1]: Koordinate[1] + Größe_kleines_Bild[0], Koordinate[0]: Koordinate[0] + Größe_kleines_Bild[1]] = kl
    io.imshow(gr)
    return io.show()
#Kombinieren der 3 Farbkanäle
def combined(A,B,Koordinate, div = False):
    if div == True:
        r = seamless_cloning_div(A[:,:,0],B[:,:,0],Koordinate)
        g = seamless_cloning_div(A[:,:,1],B[:,:,1],Koordinate)
        b = seamless_cloning_div(A[:,:,2],B[:,:,2],Koordinate)
    else:
        r = seamless_cloning_ein_Farbkanal(A[:,:,0],B[:,:,0],Koordinate)
        g = seamless_cloning_ein_Farbkanal(A[:,:,1],B[:,:,1],Koordinate)
        b = seamless_cloning_ein_Farbkanal(A[:,:,2],B[:,:,2],Koordinate)
    return np.stack((r,g,b),axis=-1).astype(int)