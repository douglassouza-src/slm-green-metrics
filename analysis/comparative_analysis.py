"""
Análise Comparativa de Impacto Ambiental entre SLMs
Script para análise estatística comparativa entre modelos
"""

import json
import pandas as pd
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

class SLMEnvironmentalAnalyzer:
    def __init__(self):
        self.models_data = {}
        self.colors = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D']
        
    def load_model_data(self, model_name, data_file):
        """Carrega dados ambientais de um modelo específico"""
        try:
            with open(data_file, 'r') as f:
                data = json.load(f)
                self.models_data[model_name] = data
                print(f"✅ Dados carregados: {model_name}")
        except Exception as e:
            print(f"❌ Erro ao carregar {model_name}: {e}")
    
    def calculate_basic_metrics(self, model_name):
        """Calcula métricas básicas para um modelo"""
        data = self.models_data[model_name]
        history = data.get('query_history', [])
        
        if not history:
            return {}
        
        emissions = [q['emissions'] for q in history]
        tokens = [q['tokens'] for q in history]
        
        metrics = {
            'total_queries': len(history),
            'total_emissions': data.get('total_emissions', 0),
            'avg_emissions_per_query': np.mean(emissions),
            'median_emissions': np.median(emissions),
            'std_emissions': np.std(emissions),
            'avg_tokens_per_query': np.mean(tokens),
            'emissions_per_token': np.mean(emissions) / np.mean(tokens),
            'total_tokens': sum(tokens)
        }
        
        return metrics
    
    def comparative_statistics(self):
        """Gera estatísticas comparativas entre modelos"""
        print("\n📊 ANÁLISE COMPARATIVA DE IMPACTO AMBIENTAL")
        print("=" * 60)
        
        comparison_data = []
        
        for model_name in self.models_data.keys():
            metrics = self.calculate_basic_metrics(model_name)
            if metrics:
                metrics['model'] = model_name
                comparison_data.append(metrics)
        
        df = pd.DataFrame(comparison_data)
        
        print("\n📈 MÉTRICAS COMPARATIVAS:")
        print(df.round(6))
        
        # Testes estatísticos
        if len(comparison_data) >= 2:
            self.statistical_tests(comparison_data)
        
        return df
    
    def statistical_tests(self, models_data):
        """Realiza testes estatísticos entre modelos"""
        print("\n🔬 TESTES ESTATÍSTICOS:")
        print("-" * 40)
        
        # Comparação de emissões entre modelos
        emissions_groups = []
        model_names = []
        
        for data in models_data:
            model_name = data['model']
            model_data = self.models_data[model_name]
            history = model_data.get('query_history', [])
            
            if history:
                emissions = [q['emissions'] for q in history]
                emissions_groups.append(emissions)
                model_names.append(model_name)
        
        if len(emissions_groups) >= 2:
            # Teste t-student para comparação pairwise
            for i in range(len(emissions_groups)):
                for j in range(i + 1, len(emissions_groups)):
                    t_stat, p_value = stats.ttest_ind(emissions_groups[i], emissions_groups[j])
                    
                    print(f"\n{model_names[i]} vs {model_names[j]}:")
                    print(f"  t-statistic: {t_stat:.4f}")
                    print(f"  p-value: {p_value:.6f}")
                    
                    if p_value < 0.05:
                        print(f"  ✅ Diferença estatisticamente significativa")
                    else:
                        print(f"  ⚠️ Sem diferença estatística significativa")
    
    def efficiency_analysis(self):
        """Análise de eficiência energética"""
        print("\n⚡ ANÁLISE DE EFICIÊNCIA ENERGÉTICA")
        print("=" * 50)
        
        efficiency_data = []
        
        for model_name, data in self.models_data.items():
            history = data.get('query_history', [])
            if history:
                emissions = [q['emissions'] for q in history]
                tokens = [q['tokens'] for q in history]
                
                # Eficiência = Emissões por token
                efficiency_scores = [e/t for e, t in zip(emissions, tokens)]
                
                efficiency_data.append({
                    'model': model_name,
                    'avg_efficiency': np.mean(efficiency_scores),
                    'std_efficiency': np.std(efficiency_scores),
                    'best_efficiency': np.min(efficiency_scores),
                    'worst_efficiency': np.max(efficiency_scores)
                })
        
        df_eff = pd.DataFrame(efficiency_data)
        print("\n🏆 RANKING DE EFICIÊNCIA (menor = melhor):")
        print(df_eff.sort_values('avg_efficiency').round(8))
        
        return df_eff
    
    def generate_summary_report(self):
        """Gera relatório resumido da análise"""
        print("\n📋 RELATÓRIO RESUMIDO - ANÁLISE AMBIENTAL SLM")
        print("=" * 60)
        
        total_emissions = sum(data.get('total_emissions', 0) for data in self.models_data.values())
        total_queries = sum(len(data.get('query_history', [])) for data in self.models_data.values())
        
        print(f"\n🌍 Impacto Total da Análise:")
        print(f"  • Total de Queries: {total_queries}")
        print(f"  • Emissões Totais: {total_emissions:.6f} kg CO₂")
        print(f"  • Média por Query: {total_emissions/total_queries:.6f} kg CO₂")
        print(f"  • Equivalente em árvores: {total_emissions/0.021:.4f} árvores/ano")
        
        print(f"\n🏆 Modelo Mais Eficiente:")
        best_model = min(self.models_data.keys(), 
                        key=lambda x: self.calculate_basic_metrics(x).get('avg_emissions_per_query', float('inf')))
        best_metrics = self.calculate_basic_metrics(best_model)
        print(f"  • Modelo: {best_model}")
        print(f"  • Emissões médias: {best_metrics.get('avg_emissions_per_query', 0):.6f} kg CO₂/query")
        
        # Recomendações
        print(f"\n💡 RECOMENDAÇÕES:")
        if total_emissions < 0.01:
            print("  🟢 Impacto ambiental muito baixo - Excelente para produção")
        elif total_emissions < 0.05:
            print("  🟡 Impacto moderado - Adequado com otimizações")
        else:
            print("  🔴 Impacto elevado - Considerar otimizações ou modelos menores")

def main():
    """Função principal para execução da análise"""
    analyzer = SLMEnvironmentalAnalyzer()
    
    # Carregar dados dos modelos (exemplo)
    # analyzer.load_model_data("Phi-2", "environmental_data_phi2.json")
    # analyzer.load_model_data("TinyLlama", "environmental_data_tinyllama.json")
    
    print("🔍 SLM Green Metrics - Análise Comparativa")
    print("Adicione os arquivos JSON dos modelos para começar a análise")
    
    # Executar análises se houver dados
    if analyzer.models_data:
        analyzer.comparative_statistics()
        analyzer.efficiency_analysis()
        analyzer.generate_summary_report()
    else:
        print("\n⚠️ Nenhum dado encontrado. Execute os modelos primeiro para gerar os arquivos JSON.")

if __name__ == "__main__":
    main()
