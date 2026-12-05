import { motion } from 'framer-motion'
import { Link } from 'react-router-dom'
import { ArrowLeft, AlertTriangle, CheckCircle2, Clock } from 'lucide-react'

export const DashboardPage = () => {
  // Mock data
  const tests = [
    { name: 'test_user_authentication', probability: 0.87, category: 'network', status: 'flaky' },
    { name: 'test_payment_processing', probability: 0.72, category: 'timing', status: 'flaky' },
    { name: 'test_data_validation', probability: 0.15, category: 'unknown', status: 'stable' },
    { name: 'test_api_integration', probability: 0.92, category: 'network', status: 'flaky' },
    { name: 'test_user_registration', probability: 0.08, category: 'unknown', status: 'stable' },
  ]

  const stats = [
    { label: 'Total Tests', value: '1,247', change: '+12%', icon: Clock },
    { label: 'Flaky Detected', value: '43', change: '-8%', icon: AlertTriangle },
    { label: 'Stable Tests', value: '1,204', change: '+15%', icon: CheckCircle2 },
  ]

  return (
    <div className="min-h-screen bg-bg-dark">
      {/* Navigation */}
      <nav className="border-b border-border-subtle px-6 py-4">
        <div className="max-w-7xl mx-auto flex items-center justify-between">
          <Link to="/" className="flex items-center gap-2 text-text-secondary hover:text-text-primary transition-colors">
            <ArrowLeft size={20} />
            <span>Back to Home</span>
          </Link>
          <h1 className="text-2xl font-bold">
            <span className="text-accent-primary">Jitter</span> Dashboard
          </h1>
          <div />
        </div>
      </nav>

      {/* Main Content */}
      <main className="max-w-7xl mx-auto px-6 py-12">
        {/* Stats */}
        <div className="grid grid-cols-1 md:grid-cols-3 gap-6 mb-12">
          {stats.map((stat, i) => (
            <motion.div
              key={stat.label}
              className="card"
              initial={{ opacity: 0, y: 20 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.4, delay: i * 0.1 }}
            >
              <div className="flex items-start justify-between mb-4">
                <div className="w-12 h-12 rounded-lg bg-accent-primary/10 border border-accent-primary/20 flex items-center justify-center">
                  <stat.icon size={24} className="text-accent-primary" />
                </div>
                <span className="text-sm text-accent-primary">{stat.change}</span>
              </div>
              <div className="text-3xl font-bold mb-1">{stat.value}</div>
              <div className="text-text-secondary">{stat.label}</div>
            </motion.div>
          ))}
        </div>

        {/* Test List */}
        <motion.div
          className="card"
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.6, delay: 0.3 }}
        >
          <h2 className="text-2xl font-bold mb-6">Test Analysis</h2>
          
          <div className="overflow-x-auto">
            <table className="w-full">
              <thead>
                <tr className="border-b border-border-subtle">
                  <th className="text-left py-3 px-4 text-text-secondary font-medium">Test Name</th>
                  <th className="text-left py-3 px-4 text-text-secondary font-medium">Probability</th>
                  <th className="text-left py-3 px-4 text-text-secondary font-medium">Category</th>
                  <th className="text-left py-3 px-4 text-text-secondary font-medium">Status</th>
                </tr>
              </thead>
              <tbody>
                {tests.map((test, i) => (
                  <motion.tr
                    key={test.name}
                    className="border-b border-border-subtle hover:bg-surface-elevated transition-colors"
                    initial={{ opacity: 0, x: -20 }}
                    animate={{ opacity: 1, x: 0 }}
                    transition={{ duration: 0.3, delay: 0.4 + i * 0.05 }}
                  >
                    <td className="py-4 px-4 font-mono text-sm">{test.name}</td>
                    <td className="py-4 px-4">
                      <div className="flex items-center gap-2">
                        <div className="w-24 h-2 bg-surface-elevated rounded-full overflow-hidden">
                          <div 
                            className={`h-full rounded-full ${
                              test.probability > 0.7 ? 'bg-accent-critical' :
                              test.probability > 0.4 ? 'bg-accent-warning' :
                              'bg-accent-primary'
                            }`}
                            style={{ width: `${test.probability * 100}%` }}
                          />
                        </div>
                        <span className="text-sm font-medium">{(test.probability * 100).toFixed(0)}%</span>
                      </div>
                    </td>
                    <td className="py-4 px-4">
                      <span className="px-2 py-1 rounded text-xs font-mono bg-surface-elevated">
                        {test.category}
                      </span>
                    </td>
                    <td className="py-4 px-4">
                      <span 
                        className={`risk-badge ${
                          test.status === 'flaky' ? 'risk-badge-high' : 'risk-badge-low'
                        }`}
                      >
                        {test.status}
                      </span>
                    </td>
                  </motion.tr>
                ))}
              </tbody>
            </table>
          </div>
        </motion.div>
      </main>
    </div>
  )
}
