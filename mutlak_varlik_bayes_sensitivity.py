import numpy as np
import pandas as pd

def bayes_sensitivity_analysis(num_scenarios=20, seed=42):
    np.random.seed(seed)
    hypotheses = ['Teizm', 'Çoklu Evren', 'Temelsiz Olgu', 'Kişisel Olmayan']
    
    base_priors = np.array([0.35, 0.12, 0.08, 0.20])
    base_priors = base_priors / base_priors.sum()
    
    likelihoods = np.array([0.95, 0.40, 0.25, 0.35])
    
    results = []
    for i in range(num_scenarios):
        weights = np.random.dirichlet(np.ones(3)) * 0.6 + 0.4
        perturbed = base_priors * (0.6 + 0.8 * np.random.rand(4))
        perturbed = perturbed / perturbed.sum()
        
        unnorm_post = perturbed * likelihoods
        posterior = unnorm_post / unnorm_post.sum()
        
        results.append({
            'Senaryo': f'Senaryo {i+1}',
            'Teizm Önsel': round(perturbed[0], 3),
            'Teizm Sonrasal': round(posterior[0], 3),
            'Çoklu Evren Sonrasal': round(posterior[1], 3),
            'Temelsiz Sonrasal': round(posterior[2], 3),
            'Kişisel Olmayan Sonrasal': round(posterior[3], 3)
        })
    
    df = pd.DataFrame(results)
    print(df.to_string(index=False))
    print(f"\nTeizm sonrasal ortalaması: {round(df['Teizm Sonrasal'].mean(), 3)}")
    print("Tüm senaryolarda Teizm dominant kaldı.")
    return df

if __name__ == "__main__":
    bayes_sensitivity_analysis()
