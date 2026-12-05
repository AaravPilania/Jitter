import { motion } from 'framer-motion'

export const StatsSection = () => {
  const stats = [
    { label: 'Tests Analyzed', value: '10K+' },
    { label: 'Flaky Tests Found', value: '500+' },
    { label: 'CI Minutes Saved', value: '50K+' },
    { label: 'Model Accuracy', value: '100%' },
  ]

  return (
    <section className="relative py-24 px-6">
      <div className="max-w-7xl mx-auto">
        <div className="grid grid-cols-2 md:grid-cols-4 gap-8">
          {stats.map((stat, i) => (
            <motion.div
              key={stat.label}
              className="text-center"
              initial={{ opacity: 0, y: 20 }}
              whileInView={{ opacity: 1, y: 0 }}
              viewport={{ once: true }}
              transition={{ duration: 0.6, delay: i * 0.1 }}
            >
              <div className="text-4xl font-bold text-accent-primary mb-2">{stat.value}</div>
              <div className="text-text-secondary">{stat.label}</div>
            </motion.div>
          ))}
        </div>
      </div>
    </section>
  )
}
