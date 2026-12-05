import { motion, useScroll, useTransform } from 'framer-motion'
import { useRef } from 'react'
import { Link } from 'react-router-dom'
import { Target, Zap, Shield, TrendingUp, ArrowRight, Github } from 'lucide-react'
import { HeroSection } from '../components/landing/HeroSection'
import { StatsSection } from '../components/landing/StatsSection'
import { FeaturesSection } from '../components/landing/FeaturesSection'
import { HowItWorksSection } from '../components/landing/HowItWorksSection'
import { CTASection } from '../components/landing/CTASection'
import { Footer } from '../components/landing/Footer'

export const LandingPage = () => {
  const containerRef = useRef<HTMLDivElement>(null)
  const { scrollYProgress } = useScroll({
    target: containerRef,
    offset: ['start start', 'end end'],
  })

  return (
    <div ref={containerRef} className="relative">
      {/* Navigation */}
      <motion.nav
        className="fixed top-0 left-0 right-0 z-50 px-6 py-4"
        initial={{ y: -100, opacity: 0 }}
        animate={{ y: 0, opacity: 1 }}
        transition={{ duration: 0.8, ease: [0.16, 1, 0.3, 1] }}
      >
        <div className="max-w-7xl mx-auto flex items-center justify-between">
          <Link 
            to="/" 
            className="text-2xl font-bold tracking-tight hover:scale-105 transition-transform duration-fast"
          >
            <span className="text-accent-primary">Jitter</span>
          </Link>
          
          <div className="flex items-center gap-6">
            <Link 
              to="/dashboard" 
              className="text-text-secondary hover:text-text-primary transition-colors duration-fast"
            >
              Dashboard
            </Link>
            <a 
              href="https://github.com" 
              target="_blank" 
              rel="noopener noreferrer"
              className="text-text-secondary hover:text-text-primary transition-colors duration-fast"
            >
              <Github size={20} />
            </a>
            <Link to="/dashboard" className="btn btn-primary">
              Get Started
              <ArrowRight size={16} className="ml-2" />
            </Link>
          </div>
        </div>
      </motion.nav>

      {/* Hero Section */}
      <HeroSection />

      {/* Stats Section */}
      <StatsSection />

      {/* Features Section */}
      <FeaturesSection />

      {/* How It Works */}
      <HowItWorksSection />

      {/* CTA Section */}
      <CTASection />

      {/* Footer */}
      <Footer />

      {/* Scroll Progress Indicator */}
      <motion.div
        className="fixed top-0 left-0 right-0 h-1 bg-accent-primary origin-left z-50"
        style={{ scaleX: scrollYProgress }}
      />
    </div>
  )
}
