/**
 * Node Details Panel Component
 *
 * Interview points:
 * 1. Detailed execution information display
 * 2. Performance metrics visualization
 * 3. Error handling and display
 */

import { Clock, CheckCircle, XCircle, AlertTriangle, Loader2 } from 'lucide-react';
import type { NodeExecution, NodeStatus } from '../types/agent';

interface NodeDetailsProps {
  executions: NodeExecution[];
  className?: string;
}

export function NodeDetails({ executions, className = '' }: NodeDetailsProps) {
  if (executions.length === 0) {
    return (
      <div className={`p-4 text-center text-gray-500 ${className}`}>
        <p className="text-sm">No execution data yet</p>
        <p className="text-xs mt-1">Submit a query to see node execution details</p>
      </div>
    );
  }

  // Calculate total duration
  const totalDuration = executions.reduce((sum, e) => sum + e.duration_ms, 0);

  // Group by status
  const statusCounts = executions.reduce(
    (acc, e) => {
      acc[e.status] = (acc[e.status] || 0) + 1;
      return acc;
    },
    {} as Record<NodeStatus, number>
  );

  return (
    <div className={`p-4 space-y-4 ${className}`}>
      {/* Summary */}
      <div className="bg-gray-50 rounded-lg p-3">
        <h3 className="font-semibold text-sm mb-2">Execution Summary</h3>
        <div className="grid grid-cols-2 gap-2 text-xs">
          <div>
            <span className="text-gray-500">Total Time:</span>
            <span className="ml-1 font-medium">{totalDuration.toFixed(0)}ms</span>
          </div>
          <div>
            <span className="text-gray-500">Nodes:</span>
            <span className="ml-1 font-medium">{executions.length}</span>
          </div>
        </div>

        {/* Status counts */}
        <div className="flex gap-3 mt-2 text-xs">
          {statusCounts.success !== undefined && (
            <div className="flex items-center gap-1 text-green-600">
              <CheckCircle className="w-3 h-3" />
              <span>{statusCounts.success}</span>
            </div>
          )}
          {statusCounts.failed !== undefined && (
            <div className="flex items-center gap-1 text-red-600">
              <XCircle className="w-3 h-3" />
              <span>{statusCounts.failed}</span>
            </div>
          )}
          {statusCounts.running !== undefined && (
            <div className="flex items-center gap-1 text-blue-600">
              <Loader2 className="w-3 h-3 animate-spin" />
              <span>{statusCounts.running}</span>
            </div>
          )}
        </div>
      </div>

      {/* Node List */}
      <div className="space-y-2">
        <h3 className="font-semibold text-sm">Node Executions</h3>
        {executions.map((exec, idx) => (
          <NodeExecutionItem key={`${exec.node_name}-${idx}`} execution={exec} />
        ))}
      </div>
    </div>
  );
}

// Individual Node Execution Item
function NodeExecutionItem({ execution }: { execution: NodeExecution }) {
  const statusConfig = {
    pending: { icon: Clock, color: 'text-gray-400', bg: 'bg-gray-50' },
    running: { icon: Loader2, color: 'text-blue-500', bg: 'bg-blue-50' },
    success: { icon: CheckCircle, color: 'text-green-500', bg: 'bg-green-50' },
    failed: { icon: XCircle, color: 'text-red-500', bg: 'bg-red-50' },
    skipped: { icon: AlertTriangle, color: 'text-yellow-500', bg: 'bg-yellow-50' },
  };

  const config = statusConfig[execution.status];
  const StatusIcon = config.icon;

  return (
    <div className={`rounded-lg p-2 text-xs ${config.bg}`}>
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-2">
          <StatusIcon
            className={`w-4 h-4 ${config.color} ${
              execution.status === 'running' ? 'animate-spin' : ''
            }`}
          />
          <span className="font-medium capitalize">
            {execution.node_name.replace(/_/g, ' ')}
          </span>
        </div>
        <div className="flex items-center gap-2 text-gray-500">
          <Clock className="w-3 h-3" />
          <span>{execution.duration_ms.toFixed(0)}ms</span>
        </div>
      </div>

      {/* Error message */}
      {execution.error_message && (
        <div className="mt-1 text-red-600 pl-6">
          {execution.error_message}
        </div>
      )}

      {/* Metadata */}
      {execution.metadata && Object.keys(execution.metadata).length > 0 && (
        <div className="mt-1 pl-6 text-gray-500">
          {Object.entries(execution.metadata).map(([key, value]) => (
            <span key={key} className="mr-2">
              {key}: {String(value)}
            </span>
          ))}
        </div>
      )}
    </div>
  );
}
