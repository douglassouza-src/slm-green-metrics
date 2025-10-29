# 🌍 SLM Green Metrics: Análise de Impacto Ambiental em Modelos de Linguagem Pequenos

## 📖 Resumo

Este projeto constitui a base para uma tese de mestrado focada na **análise comparativa do impacto ambiental** de Small Language Models (SLMs) aplicados a tarefas matemáticas. Utilizando monitoramento em tempo real de emissões de CO₂, energia consumida e eficiência computacional, o sistema fornece dados quantitativos para avaliação da sustentabilidade em IA.

## 🎯 Objetivos da Pesquisa

1. **Medir impacto ambiental** de SLMs em tarefas matemáticas especializadas
2. **Comparar eficiência energética** entre diferentes arquiteturas de modelos
3. **Analisar correlação** entre tamanho do modelo e emissões de CO₂
4. **Desenvolver metodologia** para avaliação sustentável de IA local

## 🛠️ Stack Tecnológico

### Core Frameworks
- **🤗 Transformers (Hugging Face)**: Carregamento e execução de SLMs
- **🧮 PyTorch**: Backend computacional para inferência
- **🖥️ Gradio**: Interface web interativa para testes

### Environmental Monitoring
- **🌍 CodeCarbon**: Medição de emissões de CO₂ em tempo real
- **⚡ Power Monitoring**: Consumo energético do hardware
- **📊 Metrics Collection**: CO₂, energia, tempo, tokens processados

### Knowledge Enhancement
- **📚 RAG (Retrieval-Augmented Generation)**: Base de conhecimento matemático

## 📊 Métricas Ambientais Monitoradas

### Primary Metrics
- **CO₂ Emissions (kg)**: Emissões diretas de carbono
- **Energy Consumption (kWh)**: Consumo elétrico total
- **Power Usage (Watts)**: Consumo em tempo real
- **Processing Time (seconds)**: Latência por query

### Efficiency Metrics
- **CO₂ per Token**: Eficiência por token processado
- **Energy per Query**: Consumo por pergunta matemática
- **Accuracy vs Emissions**: Trade-off precisão-impacto

## 🧮 Domínio Matemático (Focus Domain)

### Categories Avaliadas
1. **Aritmética Básica**: Operações fundamentais (+, -, ×, ÷)
2. **Álgebra**: Equações lineares, fatoração, variáveis
3. **Geometria**: Áreas, perímetros, volumes
4. **Trigonometria**: Funções, identidades, ângulos
5. **Cálculo**: Derivadas, integrais, limites

## 🔄 Metodologia Comparativa

### Modelos em Análise
- **Modelo A**: Microsoft Phi-2 (2.7B parâmetros)
- **Modelo B**: *[A ser definido]* - Pesquisa em andamento
- **Critérios**: Tamanho, arquitetura, eficiência energética

### Protocolo de Testes
1. **Setup idêntico** para ambos os modelos
2. **Mesmo hardware** (CPU, RAM, ambiente)
3. **Dataset padronizado** de problemas matemáticos
4. **Múltiplas execuções** para validação estatística

## 📈 Visualizações e Gráficos

### Gráfico 1: Emissões por Modelo
- **Tipo**: Barras comparativas
- **Dados**: CO₂ total por modelo
- **Insight**: Eficiência relativa

### Gráfico 2: Eficiência vs Precisão
- **Tipo**: Scatter plot
- **Dados**: Emissões × acurácia matemática
- **Insight**: Trade-off sustentabilidade-performance

### Gráfico 3: Evolução Temporal
- **Tipo**: Linha temporal
- **Dados**: Emissões acumuladas por sessão
- **Insight**: Padrões de consumo

## 🔧 Configuração e Instalação

### Pré-requisitos
```bash
Python 3.8+
8GB+ RAM
CPU com múltiplos cores
```

### Dependências
```bash
pip install torch transformers gradio codecarbon
```

### Execução
```bash
python chat_local_clean.py
```

## 📁 Estrutura de Projetos

```
slm-green-metrics/
├── chat_local_clean.py          # Modelo A (Phi-2)
├── chat_model_b.py              # Modelo B (pendente)
├── requirements.txt             # Dependências
├── README.md                    # Documentação
├── environmental_data.json      # Dados coletados
├── analysis/                    # Scripts de análise
│   ├── comparative_analysis.py
│   ├── visualizations.py
│   └── statistical_tests.py
└── results/                     # Resultados e gráficos
    ├── emissions_comparison.png
    ├── efficiency_analysis.png
    └── temporal_evolution.png
```

## 🎓 Contribuições Acadêmicas

### Inovações Metodológicas
1. **Protocolo padronizado** para avaliação ambiental de SLMs
2. **Métricas normalizadas** de eficiência energética
3. **Framework comparativo** replicável

### Impacto Esperado
- **Base empírica** para decisões sustentáveis em IA
- **Guidelines** para desenvolvimento de SLMs eficientes
- **Conscientização** sobre impacto ambiental de IA local

## 📊 Próximos Passos

### Fase 1: Setup Completo ✅
- [x] Implementar sistema base com Phi-2
- [x] Integrar monitoramento ambiental
- [x] Desenvolver RAG matemático

### Fase 2: Modelo B 🔄
- [ ] Selecionar segundo SLM para comparação
- [ ] Implementar sistema idêntico
- [ ] Validar equivalência funcional

### Fase 3: Coleta de Dados ⏳
- [ ] Executar bateria de testes padronizados
- [ ] Coletar métricas ambientais detalhadas
- [ ] Compilar dataset para análise

### Fase 4: Análise e Visualização ⏳
- [ ] Desenvolver scripts de análise estatística
- [ ] Criar visualizações comparativas
- [ ] Gerar relatórios técnicos

---

**🌱 Compromisso com IA Sustentável**: Esta pesquisa contribui para o desenvolvimento de inteligência artificial ambientalmente consciente, fornecendo métricas e metodologias para decisões informadas sobre o impacto ambiental de modelos de linguagem.
