import gradio as gr
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
import re
from codecarbon import EmissionsTracker

# ----------------------------
# 1️⃣ Configuração do Modelo
# ----------------------------
MODEL_NAME = "microsoft/phi-2"

print("🔄 Carregando Phi-2 (2.7B parâmetros)...")
print("⏳ Primeira execução: download de ~5GB, aguarde alguns minutos...\n")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    trust_remote_code=True,
    dtype=torch.float32,
    device_map="cpu"
)

print(f"✅ Modelo {MODEL_NAME} carregado com sucesso!")
print(f"📊 Parâmetros: {model.num_parameters():,}")
print(f"🔧 Device: CPU")
print(f"💾 Memória estimada: ~8GB RAM\n")

# ----------------------------
# 2️⃣ Sistema de Monitoramento Ambiental
# ----------------------------
tracker = EmissionsTracker(
    project_name="SLM-Math-Environmental-Analysis",
    measure_power_secs=10,
    log_level="info"
)
tracker.start()

print("🌍 Iniciando monitoramento de impacto ambiental...")
print("📊 Emissões de CO₂ serão medidas em tempo real\n")

# Variáveis globais para estatísticas
total_queries = 0
total_emissions = 0.0
query_history = []

# ----------------------------
# 3️⃣ Base de Conhecimento Matemática (RAG)
# ----------------------------
KNOWLEDGE_BASE = {
    "basic_arithmetic": """Operações Aritméticas Básicas:
Adição (+): Soma de números. Exemplo: 5 + 3 = 8
Subtração (-): Diferença entre números. Exemplo: 10 - 4 = 6
Multiplicação (*): Produto de números. Exemplo: 6 × 7 = 42
Divisão (/): Quociente entre números. Exemplo: 20 ÷ 4 = 5
Prioridade: PEMDAS (Parênteses → Expoentes → Multiplicação/Divisão → Adição/Subtração)""",
    
    "algebra_basics": """Álgebra Básica:
Equações lineares: ax + b = c
Exemplo: 2x + 3 = 11 → Resolução: 2x = 8 → x = 4
Propriedades da igualdade: Adição e multiplicação preservam igualdade
Fatoração: Comum (ax + ay = a(x + y)) e Diferença de quadrados (a² - b² = (a - b)(a + b))""",
    
    "geometry_formulas": """Fórmulas Geométricas:
Áreas: Quadrado (A = lado²), Retângulo (A = comprimento × largura), Triângulo (A = (base × altura) / 2), Círculo (A = π × r²)
Perímetros: Quadrado (P = 4 × lado), Retângulo (P = 2 × (comprimento + largura)), Círculo (P = 2 × π × r)
Volume: Cubo (V = lado³), Esfera (V = (4/3) × π × r³), Cilindro (V = π × r² × altura)""",
    
    "trigonometry": """Trigonometria:
Funções principais: seno(θ) = oposto/hipotenusa, cosseno(θ) = adjacente/hipotenusa, tangente(θ) = oposto/adjacente
Identidade fundamental: sen²θ + cos²θ = 1
Ângulos especiais: 0°(sen=0,cos=1), 30°(sen=1/2,cos=√3/2), 45°(sen=√2/2,cos=√2/2), 60°(sen=√3/2,cos=1/2), 90°(sen=1,cos=0)""",
    
    "calculus_basics": """Cálculo Básico:
Derivadas: Potência (xⁿ)' = n·xⁿ⁻¹, Constante (c)' = 0, Soma (f + g)' = f' + g'
Derivadas comuns: (x²)' = 2x, (x³)' = 3x², (√x)' = 1/(2√x), (sen x)' = cos x, (cos x)' = -sen x
Integrais: ∫xⁿ dx = xⁿ⁺¹/(n+1) + C, ∫sen x dx = -cos x + C, ∫cos x dx = sen x + C"""
}

def search_knowledge_base(query):
    """Busca contexto relevante na base de conhecimento matemático"""
    query_lower = query.lower()
    relevant_docs = []
    
    keywords = {
        "basic_arithmetic": ["soma", "addition", "+", "subtrac", "-", "multiplic", "*", "divisa", "/", "arithmetic", "calculo", "operac"],
        "algebra_basics": ["algebra", "equation", "x", "y", "variable", "incognita", "fator", "factor", "linear", "solve"],
        "geometry_formulas": ["area", "perimetro", "perimeter", "volume", "circle", "triangulo", "quadrado", "retangulo", "geometria", "geometry"],
        "trigonometry": ["seno", "cosseno", "tangent", "trig", "angulo", "angle", "sin", "cos", "tan", "trigonometry"],
        "calculus_basics": ["derivada", "integral", "derivative", "integral", "calculo", "calculus", "limite", "limit"]
    }
    
    for doc_id, keywords_list in keywords.items():
        score = sum(1 for keyword in keywords_list if keyword in query_lower)
        if score > 0:
            relevant_docs.append((doc_id, score, KNOWLEDGE_BASE[doc_id]))
    
    relevant_docs.sort(key=lambda x: x[1], reverse=True)
    return [doc[2] for doc in relevant_docs[:2]]

def chat(message, history):
    """Chat especialista em matemática com RAG e monitoramento ambiental"""
    global total_queries, total_emissions, query_history
    
    print(f"\n🧮 Mathematical Question: '{message}'")
    print("🔍 Searching mathematical knowledge base...")
    
    # Iniciar medição para esta query
    query_tracker = EmissionsTracker(
        project_name="SLM-Math-Query",
        measure_power_secs=1,
        log_level="error"
    )
    query_tracker.start()
    
    # Buscar contexto relevante
    relevant_context = search_knowledge_base(message)
    
    if relevant_context:
        print(f"📚 Found {len(relevant_context)} relevant mathematical documents")
        context_text = "\n\n".join(relevant_context)
        prompt = f"""You are a mathematics expert. Use the provided mathematical documentation to solve problems step by step and explain concepts clearly.

Mathematical Documentation:
{context_text}

Mathematical Question: {message}

Detailed Solution:"""
        max_tokens = 250
        temperature = 0.2
    else:
        print("🤖 Using general mathematical knowledge...")
        prompt = f"""You are a mathematics expert. Solve this mathematical problem step by step and explain the reasoning clearly.

Mathematical Question: {message}

Detailed Solution:"""
        max_tokens = 200
        temperature = 0.3
    
    # Tokenizar e gerar resposta
    inputs = tokenizer(prompt, return_tensors="pt", return_attention_mask=True)
    print(f"🔤 Tokens: {len(inputs['input_ids'][0])}")
    
    print("🧠 Generating expert response...")
    with torch.no_grad():
        outputs = model.generate(
            inputs['input_ids'],
            attention_mask=inputs['attention_mask'],
            max_new_tokens=max_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=0.9,
            pad_token_id=tokenizer.eos_token_id
        )
    
    # Decodificar resposta
    resposta_completa = tokenizer.decode(outputs[0], skip_special_tokens=True)
    if "Expert Answer:" in resposta_completa:
        resposta = resposta_completa.split("Expert Answer:")[-1].strip()
    else:
        resposta = resposta_completa.split("Question:")[-1].split("Expert Answer:")[-1].strip()
    
    # Parar medição e obter emissões
    query_emissions = query_tracker.stop()
    total_queries += 1
    total_emissions += query_emissions
    
    # Salvar histórico para análise
    query_history.append({
        'query': message,
        'emissions': query_emissions,
        'tokens': len(inputs['input_ids'][0]),
        'timestamp': total_queries
    })
    
    # Formatar resposta com informações ambientais
    if relevant_context:
        formatted_response = f"📚 **Based on mathematical documentation:**\n\n{resposta}\n\n*(Solution enhanced with mathematical knowledge base)*"
    else:
        formatted_response = f"🤖 **Mathematical expertise:**\n\n{resposta}"
    
    # Adicionar informações ambientais detalhadas
    env_info = f"\n\n---\n🌍 **Environmental Impact Analysis:**\n"
    env_info += f"💨 **CO₂ Emitted:** {query_emissions:.6f} kg ({query_emissions*1000:.2f} grams)\n"
    env_info += f"📊 **Session Stats:** {total_queries} queries | {total_emissions:.6f} kg total CO₂\n"
    env_info += f"⚡ **Efficiency:** {query_emissions/len(inputs['input_ids'][0])*1000:.4f} g CO₂ per token\n"
    
    # Contextualizar impacto
    if query_emissions < 0.001:
        impact_context = "🟢 Very low impact - like charging phone for 30s"
    elif query_emissions < 0.005:
        impact_context = "🟡 Low impact - like sending 100 emails"
    else:
        impact_context = "🟠 Moderate impact - like watching 10min YouTube"
    
    env_info += f"📱 **Context:** {impact_context}"
    
    formatted_response += env_info
    
    print(f"✅ Mathematical solution generated")
    print(f"🌍 Query emissions: {query_emissions:.6f} kg CO₂")
    print(f"📊 Total emissions: {total_emissions:.6f} kg CO₂ ({total_queries} queries)")
    
    return formatted_response

# ----------------------------
# 4️⃣ Interface de Chat - Mathematics Expert
# ----------------------------
with gr.Blocks(title="🧮 SLM Mathematical Expert - Environmental Analysis") as demo:
    gr.Markdown("# 🧮 SLM Mathematical Expert - Environmental Analysis")
    gr.Markdown("🤖 Small Language Model especializado em matemática com monitoramento ambiental em tempo real. Análise comparativa de impacto energético.")
    
    # Painel de estatísticas ambientais
    with gr.Row():
        with gr.Column():
            gr.Markdown("## 🌍 Environmental Impact Dashboard")
            env_stats = gr.Markdown(f"""
            📊 **Session Statistics:**
            - Total Queries: {total_queries}
            - Total CO₂ Emitted: {total_emissions:.6f} kg
            - Average per Query: {total_emissions/total_queries if total_queries > 0 else 0:.6f} kg
            - Equivalent to: {total_emissions/0.021:.4f} trees planted for a year
            """)
    
    # Chat interface
    chatbot = gr.ChatInterface(
        fn=chat,
        examples=[
            ["How to solve 2x + 5 = 13?"],
            ["Calculate the area of a circle with radius 5"],
            ["What is the derivative of x²?"],
            ["Find sin(30°)"],
            ["Explain PEMDAS with examples"],
            ["Volume of a sphere with radius 3"],
            ["Factor x² - 9"],
            ["Integration of 2x dx"]
        ],
        textbox=gr.Textbox(
            placeholder="Ask mathematical questions for environmental analysis...",
            container=False,
            scale=7
        )
    )

# ----------------------------
# 5️⃣ Execução e Relatório Final
# ----------------------------
print("\n🚀 Iniciando interface Gradio...")
print("🌐 Acesse: http://127.0.0.1:7860")
print("💡 Digite suas mensagens no navegador e acompanhe os logs aqui no terminal!\n")

try:
    demo.launch()
except KeyboardInterrupt:
    print("\n\n🛑 Encerrando aplicação...")
    print("🌍 Gerando relatório final de emissões...")
    final_emissions = tracker.stop()
    
    print(f"\n📊 **RELATÓRIO FINAL - ANÁLISE AMBIENTAL**")
    print(f"=" * 50)
    print(f"Modelo: {MODEL_NAME}")
    print(f"Total de Queries: {total_queries}")
    print(f"Emissões Totais: {final_emissions:.6f} kg CO₂")
    print(f"Média por Query: {final_emissions/total_queries if total_queries > 0 else 0:.6f} kg CO₂")
    print(f"Equivalente em árvores: {final_emissions/0.021:.4f} árvores/ano")
    
    # Salvar dados para análise posterior
    import json
    with open('environmental_data.json', 'w') as f:
        json.dump({
            'model': MODEL_NAME,
            'total_queries': total_queries,
            'total_emissions': final_emissions,
            'query_history': query_history
        }, f, indent=2)
    
    print(f"\n💾 Dados salvos em 'environmental_data.json'")
    print("\n✅ Monitoramento ambiental encerrado com sucesso!")
