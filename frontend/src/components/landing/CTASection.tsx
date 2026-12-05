import { motion } from 'framer-motion'
import { Link } from 'react-router-dom'
import { ArrowRight } from 'lucide-react'

export const CTASection = () => {
  return (
    <section className="relative py-32 px-6">
      <div className="max-w-4xl mx-auto text-center">
        <motion.div
          initial={{ opacity: 0, y: 30 }}
          whileInView={{ opacity: 1, y: 0 }}
          viewport={{ once: true }}
          className="relative overflow-hidden rounded-2xl border border-border-default bg-gradient-to-br from-surface via-surface to-surface-elevated p-12"
        >
          {/* Glow effect */}
          <div className="absolute inset-0 opacity-50">
            <div 
              className="absolute top-0 left-1/4 w-96 h-96 rounded-full blur-3xl"
              style={{ background: 'radial-gradient(circle, rgba(0, 255, 136, 0.15) 0%, transparent 70%)' }}
            />
          </div>

          <div className="relative z-10">
            <h2 className="text-4xl md:text-5xl font-bold mb-6">
              Ready to <span className="text-gradient">Eliminate</span> Flaky Tests?
            </h2>
            <p className="text-xl text-text-secondary mb-8 max-w-2xl mx-auto">
              Join teams saving thousands in CI costs with ML-powered test detection
            </p>
            <Link to="/dashboard" className="btn btn-primary text-lg px-8 py-4 inline-flex items-center">
              Get Started Now
              <ArrowRight size={20} className="ml-2" />
            </Link>
          </div>
        </motion.div>
      </div>
    </section>
  )
}
