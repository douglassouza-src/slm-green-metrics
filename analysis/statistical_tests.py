"""
Testes Estatísticos para Análise de Impacto Ambiental de SLMs
Validação estatística das diferenças entre modelos
"""

import json
import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import shapiro, levene, kruskal, friedman
import statsmodels.api as sm
from statsmodels.formula.api import ols
from statsmodels.stats.multicomp import pairwise_tukeyhsd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

class SLMStatisticalTester:
    def __init__(self):
        self.models_data = {}
        self.alpha = 0.05  # Nível de significância
        self.results = {}
        
    def load_model_data(self, model_name, data_file):
        """Carrega dados de um modelo específico"""
        try:
            with open(data_file, 'r') as f:
                data = json.load(f)
                self.models_data[model_name] = data
                print(f"✅ Dados carregados: {model_name}")
        except Exception as e:
            print(f"❌ Erro ao carregar {model_name}: {e}")
    
    def check_normality(self, data, model_name):
        """Testa normalidade dos dados usando Shapiro-Wilk"""
        if len(data) < 3:
            return False, "Dados insuficientes para teste"
        
        statistic, p_value = shapiro(data)
        is_normal = p_value > self.alpha
        
        self.results[f'{model_name}_normality'] = {
            'statistic': statistic,
            'p_value': p_value,
            'is_normal': is_normal
        }
        
        return is_normal, p_value
    
    def check_homogeneity(self, groups_data, model_names):
        """Testa homogeneidade de variâncias usando Levene"""
        if len(groups_data) < 2:
            return False, "Insuficiente grupos para comparação"
        
        statistic, p_value = levene(*groups_data)
        is_homogeneous = p_value > self.alpha
        
        self.results['homogeneity'] = {
            'statistic': statistic,
            'p_value': p_value,
            'is_homogeneous': is_homogeneous
        }
        
        return is_homogeneous, p_value
    
    def perform_t_test(self, group1, group2, model1_name, model2_name):
        """Realiza teste t para duas amostras independentes"""
        # Verificar normalidade
        norm1, p1 = self.check_normality(group1, model1_name)
        norm2, p2 = self.check_normality(group2, model2_name)
        
        if norm1 and norm2:
            # Ambas normais -> teste t paramétrico
            statistic, p_value = stats.ttest_ind(group1, group2)
            test_type = "t-test (paramétrico)"
        else:
            # Pelo menos uma não normal -> teste não paramétrico
            statistic, p_value = stats.mannwhitneyu(group1, group2, alternative='two-sided')
            test_type = "Mann-Whitney U (não paramétrico)"
        
        is_significant = p_value < self.alpha
        
        result = {
            'test_type': test_type,
            'statistic': statistic,
            'p_value': p_value,
            'is_significant': is_significant,
            'effect_size': self.calculate_cohens_d(group1, group2)
        }
        
        self.results[f'{model1_name}_vs_{model2_name}'] = result
        
        return result
    
    def calculate_cohens_d(self, group1, group2):
        """Calcula o tamanho do efeito (d de Cohen)"""
        n1, n2 = len(group1), len(group2)
        s1, s2 = np.std(group1, ddof=1), np.std(group2, ddof=1)
        mean1, mean2 = np.mean(group1), np.mean(group2)
        
        # Pooled standard deviation
        s_pooled = np.sqrt(((n1 - 1) * s1**2 + (n2 - 1) * s2**2) / (n1 + n2 - 2))
        
        # Cohen's d
        d = (mean1 - mean2) / s_pooled
        
        # Interpretação do tamanho do efeito
        if abs(d) < 0.2:
            interpretation = "pequeno"
        elif abs(d) < 0.5:
            interpretation = "médio"
        elif abs(d) < 0.8:
            interpretation = "grande"
        else:
            interpretation = "muito grande"
        
        return {'d': d, 'interpretation': interpretation}
    
    def perform_anova(self, groups_data, model_names):
        """Realiza ANOVA para múltiplos grupos"""
        # Verificar pressupostos
        homogeneity, p_hom = self.check_homogeneity(groups_data, model_names)
        
        normality_results = []
        for i, (data, name) in enumerate(zip(groups_data, model_names)):
            is_norm, p_norm = self.check_normality(data, name)
            normality_results.append(is_norm)
        
        # Preparar dados para ANOVA
        all_data = []
        all_groups = []
        
        for i, (data, name) in enumerate(zip(groups_data, model_names)):
            all_data.extend(data)
            all_groups.extend([name] * len(data))
        
        df = pd.DataFrame({'emissions': all_data, 'model': all_groups})
        
        if all(normality_results) and homogeneity:
            # Pressupostos atendidos -> ANOVA paramétrico
            model = ols('emissions ~ C(model)', data=df).fit()
            anova_table = sm.stats.anova_lm(model, typ=2)
            test_type = "ANOVA (paramétrico)"
            
            f_statistic = anova_table['F'][0]
            p_value = anova_table['PR(>F)'][0]
            
        else:
            # Pressupostos violados -> teste não paramétrico
            statistic, p_value = kruskal(*groups_data)
            test_type = "Kruskal-Wallis (não paramétrico)"
            f_statistic = statistic
        
        is_significant = p_value < self.alpha
        
        result = {
            'test_type': test_type,
            'f_statistic': f_statistic,
            'p_value': p_value,
            'is_significant': is_significant,
            'assumptions_met': all(normality_results) and homogeneity
        }
        
        self.results['anova'] = result
        
        # Post-hoc se significativo
        if is_significant and homogeneity:
            post_hoc = self.perform_post_hoc(df)
            result['post_hoc'] = post_hoc
        
        return result
    
    def perform_post_hoc(self, df):
        """Realiza teste post-hoc de Tukey"""
        tukey = pairwise_tukeyhsd(endog=df['emissions'], groups=df['model'], alpha=self.alpha)
        
        return {
            'test': 'Tukey HSD',
            'results': tukey._results_table.data[1:],  # Excluir header
            'significant_pairs': [(row[0], row[1]) for row in tukey._results_table.data[1:] if row[6] == 'True']
        }
    
    def correlation_analysis(self):
        """Análise de correlação entre variáveis"""
        correlations = {}
        
        for model_name, data in self.models_data.items():
            history = data.get('query_history', [])
            if len(history) > 1:
                emissions = [q['emissions'] for q in history]
                tokens = [q['tokens'] for q in history]
                timestamps = [q['timestamp'] for q in history]
                
                # Correlações
                corr_tokens = np.corrcoef(emissions, tokens)[0, 1]
                corr_time = np.corrcoef(emissions, timestamps)[0, 1]
                
                correlations[model_name] = {
                    'emissions_vs_tokens': corr_tokens,
                    'emissions_vs_time': corr_time
                }
        
        self.results['correlations'] = correlations
        return correlations
    
    def regression_analysis(self):
        """Análise de regressão para predição de emissões"""
        regression_results = {}
        
        for model_name, data in self.models_data.items():
            history = data.get('query_history', [])
            if len(history) > 3:
                # Preparar dados
                df = pd.DataFrame(history)
                X = df[['tokens', 'timestamp']]
                y = df['emissions']
                
                # Adicionar constante
                X = sm.add_constant(X)
                
                # Regressão linear
                model = sm.OLS(y, X).fit()
                
                regression_results[model_name] = {
                    'r_squared': model.rsquared,
                    'adj_r_squared': model.rsquared_adj,
                    'f_statistic': model.fvalue,
                    'p_value': model.f_pvalue,
                    'coefficients': {
                        'intercept': model.params['const'],
                        'tokens': model.params['tokens'],
                        'timestamp': model.params['timestamp']
                    },
                    'significant_predictors': [
                        var for var, p in model.pvalues.items() 
                        if p < self.alpha and var != 'const'
                    ]
                }
        
        self.results['regression'] = regression_results
        return regression_results
    
    def generate_statistical_report(self):
        """Gera relatório completo dos testes estatísticos"""
        print("\n🔬 RELATÓRIO DE ANÁLISE ESTATÍSTICA")
        print("=" * 60)
        
        if not self.results:
            print("⚠️ Nenhum resultado estatístico disponível")
            return
        
        # 1. Testes de Normalidade
        print("\n📊 TESTES DE NORMALIDADE (Shapiro-Wilk):")
        print("-" * 50)
        for key, result in self.results.items():
            if 'normality' in key:
                model_name = key.replace('_normality', '')
                status = "✅ Normal" if result['is_normal'] else "❌ Não normal"
                print(f"{model_name}: {status} (p = {result['p_value']:.6f})")
        
        # 2. Teste de Homogeneidade
        if 'homogeneity' in self.results:
            print(f"\n📏 HOMOGENEIDADE DE VARIÂNCIAS (Levene):")
            print("-" * 50)
            result = self.results['homogeneity']
            status = "✅ Homogêneas" if result['is_homogeneous'] else "❌ Não homogêneas"
            print(f"Variâncias: {status} (p = {result['p_value']:.6f})")
        
        # 3. ANOVA/Kruskal-Wallis
        if 'anova' in self.results:
            print(f"\n🔍 ANÁLISE DE VARIÂNCIA:")
            print("-" * 50)
            result = self.results['anova']
            status = "✅ Significativo" if result['is_significant'] else "❌ Não significativo"
            print(f"Teste: {result['test_type']}")
            print(f"Estatística: {result['f_statistic']:.4f}")
            print(f"p-valor: {result['p_value']:.6f}")
            print(f"Resultado: {status}")
            
            if 'post_hoc' in result:
                print(f"\n📌 POST-HOC (Tukey HSD):")
                for pair in result['post_hoc']['significant_pairs']:
                    print(f"  • {pair[0]} vs {pair[1]}: diferença significativa")
        
        # 4. Comparações pareadas
        print(f"\n⚖️ COMPARAÇÕES PAREADAS:")
        print("-" * 50)
        for key, result in self.results.items():
            if 'vs' in key and 'test_type' in result:
                models = key.split('_vs_')
                status = "✅ Significativo" if result['is_significant'] else "❌ Não significativo"
                print(f"{models[0]} vs {models[1]}:")
                print(f"  Teste: {result['test_type']}")
                print(f"  p-valor: {result['p_value']:.6f}")
                print(f"  Tamanho do efeito: d = {result['effect_size']['d']:.3f} ({result['effect_size']['interpretation']})")
                print(f"  Resultado: {status}\n")
        
        # 5. Correlações
        if 'correlations' in self.results:
            print(f"\n🔗 ANÁLISE DE CORRELAÇÃO:")
            print("-" * 50)
            for model, corr in self.results['correlations'].items():
                print(f"{model}:")
                print(f"  • Emissões vs Tokens: r = {corr['emissions_vs_tokens']:.3f}")
                print(f"  • Emissões vs Tempo: r = {corr['emissions_vs_time']:.3f}")
        
        # 6. Regressão
        if 'regression' in self.results:
            print(f"\n📈 ANÁLISE DE REGRESSÃO:")
            print("-" * 50)
            for model, reg in self.results['regression'].items():
                print(f"{model}:")
                print(f"  • R²: {reg['r_squared']:.3f}")
                print(f"  • R² ajustado: {reg['adj_r_squared']:.3f}")
                print(f"  • Preditores significativos: {reg['significant_predictors']}")
        
        # 7. Conclusões
        print(f"\n🎯 CONCLUSÕES ESTATÍSTICAS:")
        print("-" * 50)
        
        if 'anova' in self.results and self.results['anova']['is_significant']:
            print("✅ Existem diferenças estatisticamente significativas entre os modelos")
            
            # Encontrar melhor modelo
            best_model = min(self.models_data.keys(), 
                           key=lambda x: np.mean([q['emissions'] for q in self.models_data[x].get('query_history', [])]))
            print(f"🏆 Modelo mais eficiente estatisticamente: {best_model}")
        else:
            print("⚠️ Não há diferenças estatisticamente significativas entre os modelos")
        
        # Recomendações
        print(f"\n💡 RECOMENDAÇÕES ESTATÍSTICAS:")
        if 'regression' in self.results:
            print("• Use número de tokens como preditor principal de emissões")
        if 'correlations' in self.results:
            print("• Monitore correlações para otimização de queries")
        
        return self.results
    
    def save_results(self, filename="../results/statistical_analysis.json"):
        """Salva resultados em arquivo JSON"""
        with open(filename, 'w') as f:
            json.dump(self.results, f, indent=2, default=str)
        print(f"💾 Resultados salvos: {filename}")

def main():
    """Função principal para execução dos testes"""
    tester = SLMStatisticalTester()
    
    print("🔬 SLM Green Metrics - Testes Estatísticos")
    print("Carregue os dados JSON dos modelos para começar")
    
    # Exemplo de uso:
    # tester.load_model_data("Phi-2", "environmental_data_phi2.json")
    # tester.load_model_data("TinyLlama", "environmental_data_tinyllama.json")
    
    if len(tester.models_data) >= 2:
        # Preparar dados para testes
        groups_data = []
        model_names = []
        
        for model_name, data in tester.models_data.items():
            history = data.get('query_history', [])
            if history:
                emissions = [q['emissions'] for q in history]
                groups_data.append(emissions)
                model_names.append(model_name)
        
        # Executar testes
        if len(groups_data) == 2:
            # Comparação entre dois modelos
            tester.perform_t_test(groups_data[0], groups_data[1], model_names[0], model_names[1])
        elif len(groups_data) > 2:
            # ANOVA para múltiplos modelos
            tester.perform_anova(groups_data, model_names)
        
        # Análises adicionais
        tester.correlation_analysis()
        tester.regression_analysis()
        
        # Gerar relatório
        tester.generate_statistical_report()
        tester.save_results()
        
    else:
        print("⚠️ Carregue dados de pelo menos 2 modelos para comparação estatística")

if __name__ == "__main__":
    main()
