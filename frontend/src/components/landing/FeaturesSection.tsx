import { motion } from 'framer-motion'
import { Target, Zap, Shield, TrendingUp, Brain, GitBranch } from 'lucide-react'

export const FeaturesSection = () => {
  const features = [
    {
      icon: Brain,
      title: 'XGBoost ML Model',
      description: '100% F1 score with explainable AI and SHAP feature importance',
    },
    {
      icon: Target,
      title: 'Root Cause Classification',
      description: 'Identifies timing, concurrency, network, randomness issues',
    },
    {
      icon: Zap,
      title: 'Real-Time Detection',
      description: 'Predict flakiness before tests fail in your CI pipeline',
    },
    {
      icon: Shield,
      title: 'Auto-Quarantine',
      description: 'GitHub Action automatically marks and isolates flaky tests',
    },
    {
      icon: TrendingUp,
      title: 'CI Cost Savings',
      description: 'Reduce wasted reruns and save up to 90% of flaky-test CI time',
    },
    {
      icon: GitBranch,
      title: 'GitHub Integration',
      description: 'Seamless integration with Actions API and JUnit XML reports',
    },
  ]

  return (
    <section className="relative py-32 px-6">
      <div className="max-w-7xl mx-auto">
        <motion.div
          className="text-center mb-16"
          initial={{ opacity: 0, y: 20 }}
          whileInView={{ opacity: 1, y: 0 }}
          viewport={{ once: true }}
        >
          <h2 className="text-4xl md:text-5xl font-bold mb-4">
            Built for <span className="text-gradient">Production</span>
          </h2>
          <p className="text-xl text-text-secondary max-w-2xl mx-auto">
            Enterprise-grade ML pipeline with rigorous methodology and honest metrics
          </p>
        </motion.div>

        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-8">
          {features.map((feature, i) => (
            <motion.div
              key={feature.title}
              className="card"
              initial={{ opacity: 0, y: 30 }}
              whileInView={{ opacity: 1, y: 0 }}
              viewport={{ once: true }}
              transition={{ duration: 0.6, delay: i * 0.1 }}
            >
              <div className="w-12 h-12 rounded-lg bg-accent-primary/10 border border-accent-primary/20 flex items-center justify-center mb-4">
                <feature.icon size={24} className="text-accent-primary" />
              </div>
              <h3 className="text-xl font-bold mb-2">{feature.title}</h3>
              <p className="text-text-secondary">{feature.description}</p>
            </motion.div>
          ))}
        </div>
      </div>
    </section>
  )
}
