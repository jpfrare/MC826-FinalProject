# MC826-FinalProject
Final project of Linear Algebra and Optimization in Machine Learning

## Questão 1

Nos dados brutos, as normas isotrópicas ($L_1$, $L_2$ e $L_\infty$) sofrem forte distorção porque a variável Idade ($x_2$) possui amplitude ($25{,}0$) e desvio-padrão ($s_2 \approx 10{,}33$) muito superiores aos de $x_1$ ($s_1 \approx 2{,}72$ e amplitude $7$). Como consequência, as diferenças numéricas em $x_2$ dominam o cálculo da distância — por exemplo, na Observação 0, a coordenada de idade responde por mais de $99\%$ da soma quadrática em $L_2$ ($10{,}0499$).

Ao aplicar a padronização Z-Score ou o escalonamento Min-Max (utilizando estritamente os parâmetros estatísticos extraídos do conjunto original para evitar vazamento de dados), ambas as dimensões passam a contribuir de forma equilibrada. Isso altera inclusive a vizinhança local no $k$-NN: na métrica $L_2$, a Observação 4 ($0{,}8813$ no Z-Score; $0{,}3488$ no Min-Max) ultrapassa a Observação 3 ($0{,}9257$ no Z-Score; $0{,}3594$ no Min-Max) como vizinha mais próxima de $\mathbf{x}_{\text{novo}} = [6{,}0, 20{,}0]^T$.

Por fim, a distância de Mahalanobis incorpora internamente uma padronização multivariada (branqueamento) por meio do inverso da matriz de covariância amostral $\mathbf{S}^{-1}$, uma vez que $d_M(\mathbf{u}, \mathbf{v}) = \|\mathbf{S}^{-1/2}(\mathbf{u} - \mathbf{v})\|_2$. Além de equalizar a variância de cada atributo como o Z-Score, ela desconta a correlação entre as variáveis e torna a métrica invariante a transformações afins não-singulares, mantendo exatamente os mesmos valores ($1{,}0773$, $1{,}7525$, $2{,}1377$, $0{,}9206$, $0{,}9280$ e $2{,}1865$) com ou sem pré-processamento.

## Questão 4

#### 1. Dedução Geral
Seja $\mathcal{B} \in \mathbb{R}^{n \times m}$ uma matriz cujas três primeiras colunas são $\mathbf{x}_1, \mathbf{x}_2, \mathbf{x}_3 \in \mathbb{R}^n$, com a relação de colinearidade linear $\mathbf{x}_3 = \mathbf{x}_1 + \mathbf{x}_2$.

Como $\mathbf{x}_3$ é combinação linear de $\mathbf{x}_1$ e $\mathbf{x}_2$, as colunas de $\mathcal{B}$ são linearmente dependentes, o que implica que $\mathcal{B}$ não possui posto completo por colunas:
$$\operatorname{rank}(\mathcal{B}) < m$$

Pela propriedade fundamental do produto de Gram ($\ker(\mathcal{B}^T\mathcal{B}) = \ker(\mathcal{B})$), o posto de $\mathcal{B}^T\mathcal{B} \in \mathbb{R}^{m \times m}$ é igual ao posto de $\mathcal{B}$:
$$\operatorname{rank}(\mathcal{B}^T\mathcal{B}) = \operatorname{rank}(\mathcal{B}) < m$$

 Como a matriz quadrada $\mathcal{B}^T\mathcal{B}$ de ordem $m$ possui posto estritamente menor que $m$, ela é singular e, portanto:
$$\det(\mathcal{B}^T\mathcal{B}) = 0$$

---

#### 2. Verificação Analítica
Considerando a matriz $\mathcal{B} \in \mathbb{R}^{3 \times 3}$ definida no problema, onde $\mathbf{x}_3 = \mathbf{x}_1 + \mathbf{x}_2$:
$$\mathcal{B} = \begin{bmatrix} 2 & 1 & 3 \\ 0 & 2 & 2 \\ 1 & 0 & 1 \end{bmatrix}$$

Calculando a Hessiana $\mathbf{H} = \mathcal{B}^T\mathcal{B}$:
$$\mathcal{B}^T\mathcal{B} = \begin{bmatrix} 2 & 0 & 1 \\ 1 & 2 & 0 \\ 3 & 2 & 1 \end{bmatrix} \begin{bmatrix} 2 & 1 & 3 \\ 0 & 2 & 2 \\ 1 & 0 & 1 \end{bmatrix}  = \begin{bmatrix} 5 & 2 & 7 \\ 2 & 5 & 7 \\ 7 & 7 & 14 \end{bmatrix}$$

$$\det(\mathcal{B}^T\mathcal{B}) = 5 \cdot \det\begin{bmatrix} 5 & 7 \\ 7 & 14 \end{bmatrix} - 2 \cdot \det\begin{bmatrix} 2 & 7 \\ 7 & 14 \end{bmatrix} + 7 \cdot \det\begin{bmatrix} 2 & 5 \\ 7 & 7 \end{bmatrix}$$


$$\det(\mathcal{B}^T\mathcal{B}) = 105 + 42 - 147 = 0$$

---

#### 3. Autovalor $\lambda_3 = 0$
Para $\mathbf{H} = \mathcal{B}^T\mathcal{B} = \begin{bmatrix} 5 & 2 & 7 \\ 2 & 5 & 7 \\ 7 & 7 & 14 \end{bmatrix}$, resolvemos o polinômio característico $\det(\mathbf{H} - \lambda\mathbf{I}) = 0$:

$$\det\begin{bmatrix} 5-\lambda & 2 & 7 \\ 2 & 5-\lambda & 7 \\ 7 & 7 & 14-\lambda \end{bmatrix} = 0 \Rightarrow$$

$$-\lambda\big[(5-\lambda)^2 - 4 + 14(5-\lambda) + 28\big] = -\lambda(\lambda^2 - 24\lambda + 63) = -\lambda(\lambda - 21)(\lambda - 3) = 0$$

 $\lambda_1 = 21$, $\lambda_2 = 3$ e $\lambda_3 = 0$ (sendo $\mathbf{H}$ semidefinida positiva).

Para encontrar o autovetor associado a $\lambda_3 = 0$, resolvemos $\mathbf{H}\mathbf{v}_3 = \mathbf{0}$:

$$\begin{bmatrix} 5 & 2 & 7 \\ 2 & 5 & 7 \\ 7 & 7 & 14 \end{bmatrix} \begin{bmatrix} v_1 \\ v_2 \\ v_3 \end{bmatrix} = \begin{bmatrix} 0 \\ 0 \\ 0 \end{bmatrix} \Rightarrow \begin{cases} 5v_1 + 2v_2 + 7v_3 = 0 \\ 2v_1 + 5v_2 + 7v_3 = 0 \end{cases}$$

Subtraindo as equações, temos $v_1 = v_2$. Substituindo de volta, $7v_1 + 7v_3 = 0 \Rightarrow v_3 = -v_1$. Assim, o núcleo $\mathcal{N}(\mathbf{H})$ é gerado por:

$$\mathbf{v}_3 = \begin{bmatrix} 1 \\ 1 \\ -1 \end{bmatrix} \quad \text{(normalizado: } \hat{\mathbf{v}}_3 = \frac{1}{\sqrt{3}}\begin{bmatrix} 1 \\ 1 \\ -1 \end{bmatrix}\text{)}$$

**Sobre o vale plano:** Como $\lambda_3 = 0$, a curvatura na direção de $\mathbf{v}_3$ é nula. Qualquer deslocamento $\boldsymbol{\theta} + \alpha\mathbf{v}_3$ não altera o valor da função de custo, criando um **vale plano** de infinitos mínimos globais (reflexo da dependência linear $\mathbf{b}_1 + \mathbf{b}_2 = \mathbf{b}_3$).

#### 4. Verificação da Regularização de Ridge

Para a função de perda regularizada $\mathcal{L}(w) = \frac{1}{2}\|\mathcal{B}w - y\|_2^2 + \frac{\lambda}{2}\|w\|_2^2$, sua matriz Hessiana é dada por:
$$\nabla^2 \mathcal{L}(w) = \mathcal{B}^T \mathcal{B} + \lambda I$$

Como $\mathcal{B}^T \mathcal{B} \in \mathbb{R}^{m \times m}$ é uma matriz real e simétrica, pelo Teorema Espectral ela admite a decomposição $\mathcal{B}^T \mathcal{B} = Q\Lambda Q^{T}$, com $Q$ ortonormal ($QQ^T = I$) e $\Lambda = \operatorname{diag}(\lambda_1, \lambda_2, \dots, \lambda_m)$, onde $\lambda_i \ge 0$ e $\lambda_{\min} = 0$.

Substituindo na expressão da Hessiana, obtemos:
$$\nabla^2 \mathcal{L}(w) = Q\Lambda Q^{T} + \lambda QQ^{T} = Q(\Lambda + \lambda I)Q^{T}$$

Logo, os autovalores da Hessiana regularizada passam a ser $\tilde{\lambda}_i = \lambda_i + \lambda$. Como $\lambda_{\min} = 0$, para qualquer $\lambda > 0$ (isto é, $\lambda > -\lambda_{\min}$), todos os autovalores satisfazem $\tilde{\lambda}_i > 0$. Dessa forma, a Hessiana torna-se definida positiva, eliminando o vale plano e restaurando a estrita convexidade da função de perda (garantindo um único mínimo global).

