"""
Visualizações para Análise de Impacto Ambiental de SLMs
Geração dos 3 gráficos principais para a tese
"""

import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import matplotlib.patches as mpatches

# Configuração visual profissional
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")
plt.rcParams['font.size'] = 12
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['xtick.labelsize'] = 10
plt.rcParams['ytick.labelsize'] = 10
plt.rcParams['legend.fontsize'] = 11

class SLMVisualizer:
    def __init__(self):
        self.models_data = {}
        self.colors = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D']
        self.output_dir = Path("../results")
        self.output_dir.mkdir(exist_ok=True)
        
    def load_model_data(self, model_name, data_file):
        """Carrega dados de um modelo específico"""
        try:
            with open(data_file, 'r') as f:
                data = json.load(f)
                self.models_data[model_name] = data
                print(f"✅ Dados carregados: {model_name}")
        except Exception as e:
            print(f"❌ Erro ao carregar {model_name}: {e}")
    
    def plot_emissions_comparison(self):
        """Gráfico 1: Comparação de Emissões por Modelo"""
        print("\n📊 Gerando Gráfico 1: Emissões por Modelo")
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Dados para o gráfico
        models = []
        total_emissions = []
        avg_emissions = []
        
        for model_name, data in self.models_data.items():
            history = data.get('query_history', [])
            if history:
                models.append(model_name)
                total_emissions.append(data.get('total_emissions', 0))
                emissions = [q['emissions'] for q in history]
                avg_emissions.append(np.mean(emissions))
        
        # Gráfico de barras - Emissões Totais
        bars1 = ax1.bar(models, total_emissions, color=self.colors[:len(models)], alpha=0.8, edgecolor='black')
        ax1.set_title('Emissões Totais de CO₂ por Modelo', fontweight='bold', pad=20)
        ax1.set_ylabel('CO₂ Emitido (kg)', fontweight='bold')
        ax1.set_xlabel('Modelo SLM', fontweight='bold')
        
        # Adicionar valores nas barras
        for bar, value in zip(bars1, total_emissions):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + height*0.01,
                    f'{value:.6f}', ha='center', va='bottom', fontweight='bold')
        
        # Gráfico de barras - Emissões Médias por Query
        bars2 = ax2.bar(models, avg_emissions, color=self.colors[:len(models)], alpha=0.8, edgecolor='black')
        ax2.set_title('Emissões Médias por Query', fontweight='bold', pad=20)
        ax2.set_ylabel('CO₂ Médio (kg por query)', fontweight='bold')
        ax2.set_xlabel('Modelo SLM', fontweight='bold')
        
        # Adicionar valores nas barras
        for bar, value in zip(bars2, avg_emissions):
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height + height*0.01,
                    f'{value:.6f}', ha='center', va='bottom', fontweight='bold')
        
        # Ajustar layout
        plt.tight_layout()
        
        # Salvar gráfico
        output_file = self.output_dir / "emissions_comparison.png"
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"💾 Gráfico salvo: {output_file}")
        
        plt.show()
        
    def plot_efficiency_vs_accuracy(self):
        """Gráfico 2: Eficiência vs Precisão (Trade-off)"""
        print("\n📈 Gerando Gráfico 2: Eficiência vs Precisão")
        
        fig, ax = plt.subplots(1, 1, figsize=(12, 8))
        
        # Dados para o gráfico
        plot_data = []
        
        for model_name, data in self.models_data.items():
            history = data.get('query_history', [])
            if history:
                emissions = [q['emissions'] for q in history]
                tokens = [q['tokens'] for q in history]
                
                # Eficiência = Emissões por token (menor = melhor)
                efficiency_scores = [e/t for e, t in zip(emissions, tokens)]
                avg_efficiency = np.mean(efficiency_scores)
                
                # Simulação de precisão (placeholder - substituir com dados reais)
                # Baseado no tamanho do modelo: modelos maiores geralmente mais precisos
                model_size = model_name.split('-')[-1] if '-' in model_name else '2.7B'
                size_gb = float(model_size.replace('B', '')) if 'B' in model_size else 2.7
                accuracy = min(0.95, 0.70 + (size_gb / 10))  # Simulação
                
                plot_data.append({
                    'model': model_name,
                    'efficiency': avg_efficiency * 1000,  # Converter para g CO₂/token
                    'accuracy': accuracy * 100,  # Converter para percentual
                    'size': size_gb
                })
        
        # Criar scatter plot
        for i, data in enumerate(plot_data):
            ax.scatter(data['efficiency'], data['accuracy'], 
                      s=data['size']*100,  # Tamanho baseado no tamanho do modelo
                      color=self.colors[i], alpha=0.7, edgecolor='black', linewidth=2,
                      label=data['model'])
            
            # Adicionar labels
            ax.annotate(data['model'], 
                       (data['efficiency'], data['accuracy']),
                       xytext=(5, 5), textcoords='offset points',
                       fontweight='bold', fontsize=10)
        
        # Configurar gráfico
        ax.set_title('Trade-off: Eficiência Energética vs Precisão Matemática', 
                    fontweight='bold', pad=20)
        ax.set_xlabel('Eficiência (g CO₂ por token)', fontweight='bold')
        ax.set_ylabel('Precisão Matemática (%)', fontweight='bold')
        ax.legend(loc='upper right', frameon=True, fancybox=True, shadow=True)
        ax.grid(True, alpha=0.3)
        
        # Adicionar zonas de preferência
        ax.axhspan(85, 100, alpha=0.1, color='green', label='Alta Precisão')
        ax.axvspan(0, 0.01, alpha=0.1, color='blue', label='Alta Eficiência')
        
        # Ajustar layout
        plt.tight_layout()
        
        # Salvar gráfico
        output_file = self.output_dir / "efficiency_analysis.png"
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"💾 Gráfico salvo: {output_file}")
        
        plt.show()
        
    def plot_temporal_evolution(self):
        """Gráfico 3: Evolução Temporal das Emissões"""
        print("\n⏰ Gerando Gráfico 3: Evolução Temporal")
        
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))
        
        # Gráfico 1: Emissões acumuladas ao longo do tempo
        for i, (model_name, data) in enumerate(self.models_data.items()):
            history = data.get('query_history', [])
            if history:
                # Ordenar por timestamp
                history_sorted = sorted(history, key=lambda x: x['timestamp'])
                
                timestamps = [q['timestamp'] for q in history_sorted]
                emissions = [q['emissions'] for q in history_sorted]
                
                # Emissões acumuladas
                cumulative = np.cumsum(emissions)
                
                ax1.plot(timestamps, cumulative, 
                        color=self.colors[i], linewidth=3, marker='o', markersize=6,
                        label=model_name, alpha=0.8)
        
        ax1.set_title('Emissões Acumuladas de CO₂ ao Longo das Queries', 
                     fontweight='bold', pad=20)
        ax1.set_xlabel('Número da Query', fontweight='bold')
        ax1.set_ylabel('CO₂ Acumulado (kg)', fontweight='bold')
        ax1.legend(loc='upper left', frameon=True, fancybox=True, shadow=True)
        ax1.grid(True, alpha=0.3)
        
        # Gráfico 2: Emissões por query individual
        for i, (model_name, data) in enumerate(self.models_data.items()):
            history = data.get('query_history', [])
            if history:
                history_sorted = sorted(history, key=lambda x: x['timestamp'])
                
                timestamps = [q['timestamp'] for q in history_sorted]
                emissions = [q['emissions'] * 1000 for q in history_sorted]  # Converter para gramas
                
                ax2.bar(timestamps, emissions, 
                       color=self.colors[i], alpha=0.7, width=0.8,
                       label=model_name)
        
        ax2.set_title('Emissões Individuais por Query', fontweight='bold', pad=20)
        ax2.set_xlabel('Número da Query', fontweight='bold')
        ax2.set_ylabel('CO₂ por Query (gramas)', fontweight='bold')
        ax2.legend(loc='upper right', frameon=True, fancybox=True, shadow=True)
        ax2.grid(True, alpha=0.3)
        
        # Ajustar layout
        plt.tight_layout()
        
        # Salvar gráfico
        output_file = self.output_dir / "temporal_evolution.png"
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"💾 Gráfico salvo: {output_file}")
        
        plt.show()
        
    def generate_all_visualizations(self):
        """Gera todos os gráficos de uma vez"""
        print("🎨 SLM Green Metrics - Gerando Visualizações")
        print("=" * 50)
        
        if not self.models_data:
            print("⚠️ Nenhum dado encontrado. Carregue os dados dos modelos primeiro.")
            return
        
        try:
            self.plot_emissions_comparison()
            self.plot_efficiency_vs_accuracy()
            self.plot_temporal_evolution()
            
            print("\n✅ Todas as visualizações geradas com sucesso!")
            print(f"📁 Arquivos salvos em: {self.output_dir.absolute()}")
            
        except Exception as e:
            print(f"❌ Erro ao gerar visualizações: {e}")
    
    def create_summary_dashboard(self):
        """Cria um dashboard resumido com todos os gráficos"""
        print("\n📊 Criando Dashboard Resumido")
        
        fig = plt.figure(figsize=(20, 12))
        
        # Criar grid para subplots
        gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
        
        # Título principal
        fig.suptitle('SLM Green Metrics - Análise Comparativa de Impacto Ambiental', 
                    fontsize=18, fontweight='bold', y=0.98)
        
        # Subplot 1: Emissões totais
        ax1 = fig.add_subplot(gs[0, 0])
        models = list(self.models_data.keys())
        total_emissions = [data.get('total_emissions', 0) for data in self.models_data.values()]
        bars = ax1.bar(models, total_emissions, color=self.colors[:len(models)], alpha=0.8)
        ax1.set_title('Emissões Totais (kg CO₂)', fontweight='bold')
        ax1.tick_params(axis='x', rotation=45)
        
        # Subplot 2: Emissões médias
        ax2 = fig.add_subplot(gs[0, 1])
        avg_emissions = []
        for data in self.models_data.values():
            history = data.get('query_history', [])
            if history:
                emissions = [q['emissions'] for q in history]
                avg_emissions.append(np.mean(emissions))
            else:
                avg_emissions.append(0)
        
        bars2 = ax2.bar(models, avg_emissions, color=self.colors[:len(models)], alpha=0.8)
        ax2.set_title('Emissões Médias por Query (kg CO₂)', fontweight='bold')
        ax2.tick_params(axis='x', rotation=45)
        
        # Subplot 3: Eficiência
        ax3 = fig.add_subplot(gs[0, 2])
        efficiency_scores = []
        for data in self.models_data.values():
            history = data.get('query_history', [])
            if history:
                emissions = [q['emissions'] for q in history]
                tokens = [q['tokens'] for q in history]
                efficiency = np.mean([e/t for e, t in zip(emissions, tokens)]) * 1000
                efficiency_scores.append(efficiency)
            else:
                efficiency_scores.append(0)
        
        bars3 = ax3.bar(models, efficiency_scores, color=self.colors[:len(models)], alpha=0.8)
        ax3.set_title('Eficiência (g CO₂/token)', fontweight='bold')
        ax3.tick_params(axis='x', rotation=45)
        
        # Subplot 4: Evolução temporal (combinado)
        ax4 = fig.add_subplot(gs[1, :])
        for i, (model_name, data) in enumerate(self.models_data.items()):
            history = data.get('query_history', [])
            if history:
                history_sorted = sorted(history, key=lambda x: x['timestamp'])
                timestamps = [q['timestamp'] for q in history_sorted]
                emissions = [q['emissions'] for q in history_sorted]
                cumulative = np.cumsum(emissions)
                ax4.plot(timestamps, cumulative, color=self.colors[i], linewidth=2, 
                        marker='o', label=model_name)
        
        ax4.set_title('Emissões Acumuladas ao Longo do Tempo', fontweight='bold')
        ax4.set_xlabel('Query Number')
        ax4.set_ylabel('CO₂ Acumulado (kg)')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        # Subplot 5: Estatísticas resumidas
        ax5 = fig.add_subplot(gs[2, :])
        ax5.axis('off')
        
        # Criar tabela de estatísticas
        stats_text = "📊 ESTATÍSTICAS RESUMIDAS\n" + "="*50 + "\n\n"
        
        for model_name, data in self.models_data.items():
            history = data.get('query_history', [])
            if history:
                emissions = [q['emissions'] for q in history]
                stats_text += f"🤖 {model_name}:\n"
                stats_text += f"  • Queries: {len(history)}\n"
                stats_text += f"  • Total CO₂: {data.get('total_emissions', 0):.6f} kg\n"
                stats_text += f"  • Média/Query: {np.mean(emissions):.6f} kg\n"
                stats_text += f"  • Desvio Padrão: {np.std(emissions):.6f} kg\n\n"
        
        ax5.text(0.05, 0.95, stats_text, transform=ax5.transAxes, fontsize=11,
                verticalalignment='top', fontfamily='monospace',
                bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.8))
        
        # Salvar dashboard
        output_file = self.output_dir / "environmental_dashboard.png"
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"💾 Dashboard salvo: {output_file}")
        
        plt.show()

def main():
    """Função principal"""
    visualizer = SLMVisualizer()
    
    print("🎨 SLM Green Metrics - Sistema de Visualizações")
    print("Carregue os dados JSON dos modelos para gerar os gráficos")
    
    # Exemplo de uso (comentar quando tiver dados reais)
    # visualizer.load_model_data("Phi-2", "environmental_data_phi2.json")
    # visualizer.load_model_data("TinyLlama", "environmental_data_tinyllama.json")
    
    if visualizer.models_data:
        visualizer.generate_all_visualizations()
        visualizer.create_summary_dashboard()
    else:
        print("\n⚠️ Execute os modelos primeiro para gerar os dados JSON")

if __name__ == "__main__":
    main()
