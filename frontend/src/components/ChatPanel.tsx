/**
 * Chat Panel Component
 *
 * Interview points:
 * 1. Real-time chat interface
 * 2. Loading states and user feedback
 * 3. Message formatting with sources
 */

import { useState, useRef, useEffect } from 'react';
import { Send, Loader2, User, Bot, AlertCircle, CheckCircle } from 'lucide-react';
import type { ChatMessage } from '../types/agent';

interface ChatPanelProps {
  messages: ChatMessage[];
  onSendMessage: (message: string) => void;
  isLoading: boolean;
  className?: string;
}

export function ChatPanel({
  messages,
  onSendMessage,
  isLoading,
  className = '',
}: ChatPanelProps) {
  const [input, setInput] = useState('');
  const messagesEndRef = useRef<HTMLDivElement>(null);

  // Auto scroll to bottom when new messages arrive
  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages]);

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (input.trim() && !isLoading) {
      onSendMessage(input.trim());
      setInput('');
    }
  };

  return (
    <div className={`flex flex-col h-full ${className}`}>
      {/* Messages Area */}
      <div className="flex-1 overflow-y-auto p-4 space-y-4">
        {messages.length === 0 && (
          <div className="text-center text-gray-500 mt-8">
            <Bot className="w-12 h-12 mx-auto mb-4 text-gray-400" />
            <p className="text-lg font-medium">Multi-Agent RAG System</p>
            <p className="text-sm mt-2">
              Ask any question and watch the agents work together to find the answer.
            </p>
          </div>
        )}

        {messages.map((message) => (
          <MessageBubble key={message.id} message={message} />
        ))}

        {isLoading && (
          <div className="flex items-center gap-2 text-gray-500 chat-message">
            <Bot className="w-5 h-5" />
            <Loader2 className="w-4 h-4 animate-spin" />
            <span className="text-sm">Processing your query...</span>
          </div>
        )}

        <div ref={messagesEndRef} />
      </div>

      {/* Input Area */}
      <form onSubmit={handleSubmit} className="border-t p-4">
        <div className="flex gap-2">
          <input
            type="text"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            placeholder="Ask a question..."
            disabled={isLoading}
            className="flex-1 px-4 py-2 border rounded-lg focus:outline-none focus:ring-2 focus:ring-blue-500 disabled:bg-gray-100"
          />
          <button
            type="submit"
            disabled={isLoading || !input.trim()}
            className="px-4 py-2 bg-blue-600 text-white rounded-lg hover:bg-blue-700 disabled:bg-gray-400 disabled:cursor-not-allowed transition-colors"
          >
            <Send className="w-5 h-5" />
          </button>
        </div>
      </form>
    </div>
  );
}

// Message Bubble Component
function MessageBubble({ message }: { message: ChatMessage }) {
  const isUser = message.role === 'user';
  const isSystem = message.role === 'system';

  return (
    <div
      className={`flex gap-3 chat-message ${
        isUser ? 'justify-end' : 'justify-start'
      }`}
    >
      {!isUser && (
        <div
          className={`w-8 h-8 rounded-full flex items-center justify-center ${
            isSystem ? 'bg-yellow-100' : 'bg-blue-100'
          }`}
        >
          {isSystem ? (
            <AlertCircle className="w-5 h-5 text-yellow-600" />
          ) : (
            <Bot className="w-5 h-5 text-blue-600" />
          )}
        </div>
      )}

      <div
        className={`max-w-[70%] rounded-lg p-3 ${
          isUser
            ? 'bg-blue-600 text-white'
            : isSystem
            ? 'bg-yellow-50 border border-yellow-200'
            : 'bg-gray-100'
        }`}
      >
        <p className="text-sm whitespace-pre-wrap">{message.content}</p>

        {/* Sources */}
        {message.sources && message.sources.length > 0 && (
          <div className="mt-2 pt-2 border-t border-gray-200">
            <p className="text-xs text-gray-500 mb-1">Sources:</p>
            <div className="flex flex-wrap gap-1">
              {message.sources.map((source, idx) => (
                <span
                  key={idx}
                  className="text-xs bg-gray-200 px-2 py-0.5 rounded"
                >
                  {source}
                </span>
              ))}
            </div>
          </div>
        )}

        {/* Quality Score */}
        {message.qualityScore !== undefined && (
          <div className="mt-2 flex items-center gap-1 text-xs text-gray-500">
            <CheckCircle className="w-3 h-3 text-green-500" />
            <span>Quality: {(message.qualityScore * 100).toFixed(0)}%</span>
          </div>
        )}

        {/* Node Executions Summary */}
        {message.nodeExecutions && message.nodeExecutions.length > 0 && (
          <div className="mt-2 text-xs text-gray-500">
            <span>
              Processed in{' '}
              {message.nodeExecutions.reduce(
                (sum, n) => sum + n.duration_ms,
                0
              ).toFixed(0)}
              ms
            </span>
          </div>
        )}

        {/* Timestamp */}
        <p className="text-xs opacity-50 mt-1">
          {message.timestamp.toLocaleTimeString()}
        </p>
      </div>

      {isUser && (
        <div className="w-8 h-8 rounded-full bg-gray-200 flex items-center justify-center">
          <User className="w-5 h-5 text-gray-600" />
        </div>
      )}
    </div>
  );
}
