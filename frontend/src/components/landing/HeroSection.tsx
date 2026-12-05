import { motion } from 'framer-motion'
import { Link } from 'react-router-dom'
import { ArrowRight, Sparkles } from 'lucide-react'

export const HeroSection = () => {
  return (
    <section className="relative min-h-screen flex items-center justify-center overflow-hidden px-6">
      {/* Background gradient orbs */}
      <div className="absolute inset-0 overflow-hidden pointer-events-none">
        <motion.div
          className="absolute top-1/4 -left-32 w-96 h-96 rounded-full blur-3xl opacity-20"
          style={{ background: 'radial-gradient(circle, #00ff88 0%, transparent 70%)' }}
          animate={{
            scale: [1, 1.2, 1],
            x: [0, 50, 0],
            y: [0, -30, 0],
          }}
          transition={{
            duration: 8,
            repeat: Infinity,
            ease: 'easeInOut',
          }}
        />
        <motion.div
          className="absolute bottom-1/4 -right-32 w-96 h-96 rounded-full blur-3xl opacity-20"
          style={{ background: 'radial-gradient(circle, #ffed29 0%, transparent 70%)' }}
          animate={{
            scale: [1, 1.3, 1],
            x: [0, -50, 0],
            y: [0, 40, 0],
          }}
          transition={{
            duration: 10,
            repeat: Infinity,
            ease: 'easeInOut',
          }}
        />
        <motion.div
          className="absolute top-1/2 left-1/2 w-96 h-96 rounded-full blur-3xl opacity-10"
          style={{ 
            background: 'radial-gradient(circle, #00d4ff 0%, transparent 70%)',
            transform: 'translate(-50%, -50%)',
          }}
          animate={{
            scale: [1, 1.1, 1],
            rotate: [0, 90, 0],
          }}
          transition={{
            duration: 12,
            repeat: Infinity,
            ease: 'linear',
          }}
        />
      </div>

      {/* Content */}
      <div className="relative z-10 max-w-6xl mx-auto text-center">
        {/* Badge */}
        <motion.div
          className="inline-flex items-center gap-2 px-4 py-2 rounded-full border border-border-default bg-surface/50 backdrop-blur-sm mb-8"
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.6, delay: 0.2 }}
        >
          <Sparkles size={16} className="text-accent-primary" />
          <span className="text-sm text-text-secondary">ML-Powered Flaky Test Detection</span>
        </motion.div>

        {/* Headline */}
        <motion.h1
          className="text-6xl md:text-7xl lg:text-8xl font-bold mb-6 leading-tight"
          initial={{ opacity: 0, y: 30 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.8, delay: 0.3 }}
        >
          <span className="inline-block">Stop</span>{' '}
          <span className="inline-block text-gradient">Wasting</span>{' '}
          <span className="inline-block">CI</span>{' '}
          <span className="inline-block">Minutes</span>
        </motion.h1>

        {/* Subheadline */}
        <motion.p
          className="text-xl md:text-2xl text-text-secondary max-w-3xl mx-auto mb-12 leading-relaxed"
          initial={{ opacity: 0, y: 30 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.8, delay: 0.5 }}
        >
          Identify and quarantine flaky tests{' '}
          <span className="text-text-primary font-medium">before they fail.</span>{' '}
          Built with XGBoost and explainable AI.
        </motion.p>

        {/* CTA Buttons */}
        <motion.div
          className="flex flex-col sm:flex-row items-center justify-center gap-4"
          initial={{ opacity: 0, y: 30 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.8, delay: 0.7 }}
        >
          <Link to="/dashboard" className="btn btn-primary text-lg px-8 py-4">
            Try It Now
            <ArrowRight size={20} className="ml-2" />
          </Link>
          <a 
            href="https://github.com" 
            target="_blank" 
            rel="noopener noreferrer"
            className="btn btn-secondary text-lg px-8 py-4"
          >
            View on GitHub
          </a>
        </motion.div>

        {/* Metrics Preview */}
        <motion.div
          className="mt-20 grid grid-cols-1 md:grid-cols-3 gap-8 max-w-4xl mx-auto"
          initial={{ opacity: 0, y: 40 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.8, delay: 0.9 }}
        >
          <MetricCard
            value="1.00"
            label="F1 Score"
            description="Perfect prediction accuracy"
            delay={1.0}
          />
          <MetricCard
            value="90%"
            label="CI Time Saved"
            description="Eliminate false reruns"
            delay={1.1}
          />
          <MetricCard
            value="$135"
            label="Monthly Savings"
            description="Reduced cloud costs"
            delay={1.2}
          />
        </motion.div>
      </div>

      {/* Scroll indicator */}
      <motion.div
        className="absolute bottom-12 left-1/2 transform -translate-x-1/2"
        initial={{ opacity: 0 }}
        animate={{ opacity: 1, y: [0, 10, 0] }}
        transition={{
          opacity: { delay: 1.5, duration: 0.8 },
          y: { duration: 2, repeat: Infinity, ease: 'easeInOut' },
        }}
      >
        <div className="w-6 h-10 border-2 border-border-default rounded-full flex items-start justify-center p-1">
          <motion.div
            className="w-1.5 h-1.5 bg-text-secondary rounded-full"
            animate={{ y: [0, 20, 0] }}
            transition={{ duration: 2, repeat: Infinity, ease: 'easeInOut' }}
          />
        </div>
      </motion.div>
    </section>
  )
}

interface MetricCardProps {
  value: string
  label: string
  description: string
  delay: number
}

const MetricCard = ({ value, label, description, delay }: MetricCardProps) => {
  return (
    <motion.div
      className="relative overflow-hidden rounded-lg border border-border-default bg-surface/50 backdrop-blur-sm p-6 group hover:border-border-emphasis transition-all duration-normal"
      initial={{ opacity: 0, y: 20 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.6, delay }}
      whileHover={{ y: -4 }}
    >
      {/* Hover glow effect */}
      <div className="absolute inset-0 opacity-0 group-hover:opacity-100 transition-opacity duration-normal">
        <div 
          className="absolute inset-0 blur-xl opacity-50"
          style={{ background: 'radial-gradient(circle at center, rgba(0, 255, 136, 0.1) 0%, transparent 70%)' }}
        />
      </div>

      <div className="relative z-10">
        <div className="text-4xl md:text-5xl font-bold text-accent-primary mb-2">
          {value}
        </div>
        <div className="text-lg font-medium text-text-primary mb-1">
          {label}
        </div>
        <div className="text-sm text-text-secondary">
          {description}
        </div>
      </div>
    </motion.div>
  )
}
