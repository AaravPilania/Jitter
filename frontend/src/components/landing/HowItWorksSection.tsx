import { motion } from 'framer-motion'

export const HowItWorksSection = () => {
  const steps = [
    { number: '01', title: 'Ingest CI Data', description: 'Connect GitHub Actions, JUnit XML reports, and test source code' },
    { number: '02', title: 'Extract Features', description: 'Analyze execution patterns and static code signals' },
    { number: '03', title: 'Predict Flakiness', description: 'XGBoost model classifies tests with SHAP explanations' },
    { number: '04', title: 'Auto-Quarantine', description: 'GitHub Action comments on PRs and isolates flaky tests' },
  ]

  return (
    <section className="relative py-32 px-6 bg-surface/30">
      <div className="max-w-7xl mx-auto">
        <motion.div
          className="text-center mb-20"
          initial={{ opacity: 0, y: 20 }}
          whileInView={{ opacity: 1, y: 0 }}
          viewport={{ once: true }}
        >
          <h2 className="text-4xl md:text-5xl font-bold mb-4">How It Works</h2>
          <p className="text-xl text-text-secondary max-w-2xl mx-auto">
            Four-step pipeline from CI data to actionable insights
          </p>
        </motion.div>

        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-8">
          {steps.map((step, i) => (
            <motion.div
              key={step.number}
              className="relative"
              initial={{ opacity: 0, y: 30 }}
              whileInView={{ opacity: 1, y: 0 }}
              viewport={{ once: true }}
              transition={{ duration: 0.6, delay: i * 0.15 }}
            >
              {/* Connector line */}
              {i < steps.length - 1 && (
                <div className="hidden lg:block absolute top-16 left-full w-full h-px bg-gradient-to-r from-border-default to-transparent" />
              )}

              <div className="relative">
                <div className="text-6xl font-bold text-accent-primary/20 mb-4">
                  {step.number}
                </div>
                <h3 className="text-xl font-bold mb-2">{step.title}</h3>
                <p className="text-text-secondary">{step.description}</p>
              </div>
            </motion.div>
          ))}
        </div>
      </div>
    </section>
  )
}
