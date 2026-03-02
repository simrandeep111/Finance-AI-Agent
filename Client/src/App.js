// App.js 
import React, { useState, useEffect } from 'react'; 
import MainAppLayout from './MainAppLayout'; 
import { checkServerHealth, resetMockDataFlag } from './services/api'; 
import { Sparkles, AlertTriangle, RefreshCw } from 'lucide-react';  

function App() {   
  const [isLoading, setIsLoading] = useState(true);   
  const [serverConnected, setServerConnected] = useState(false);   
  const [isMockMode, setIsMockMode] = useState(false);
  const [error, setError] = useState(null);    
  
  const checkConnection = async () => {
    try {
      // Check if the backend server is running
      const healthStatus = await checkServerHealth();
      if (healthStatus && healthStatus.status === 'ok') {
        setServerConnected(true);
        setIsMockMode(false);
        console.log(`Connected to backend, using model: ${healthStatus.model}`);
      } else if (healthStatus && healthStatus.status === 'mock') {
        setServerConnected(false);
        setIsMockMode(true);
        console.log('Using mock data mode as server is unavailable');
      } else {
        setError('Backend server is not responding correctly.');
        setIsMockMode(true);
      }
    } catch (err) {
      console.error('Server connection error:', err);
      setError('Failed to connect to the backend server. The app will use simulated data instead.');
      setIsMockMode(true);
    } finally {
      // Simulate a minimum loading time for better UX
      setTimeout(() => {
        setIsLoading(false);
      }, 1000);
    }
  };
  
  useEffect(() => {
    checkConnection();
  }, []);
  
  const handleRetryConnection = async () => {
    setIsLoading(true);
    setError(null);
    
    const success = await resetMockDataFlag();
    if (success) {
      setIsMockMode(false);
      setServerConnected(true);
    } else {
      setIsMockMode(true);
      setError('Still unable to connect to the server. Continuing with simulated data.');
    }
    
    setIsLoading(false);
  };
  
  if (isLoading) {     
    return (       
      <div className="h-screen w-screen flex flex-col items-center justify-center bg-gray-900 text-white">         
        <div className="text-center">           
          <div className="flex items-center justify-center mb-6">             
            <Sparkles className="text-blue-400 mr-2" size={32} />             
            <h1 className="text-3xl font-bold bg-clip-text text-transparent bg-gradient-to-r from-blue-400 to-purple-500">               
              Market Research AI Agent             
            </h1>           
          </div>           
          <div className="animate-pulse flex space-x-4 mb-8">             
            <div className="h-2 w-16 bg-blue-400 rounded"></div>             
            <div className="h-2 w-16 bg-blue-500 rounded"></div>             
            <div className="h-2 w-16 bg-blue-600 rounded"></div>             
            <div className="h-2 w-16 bg-purple-400 rounded"></div>             
            <div className="h-2 w-16 bg-purple-500 rounded"></div>           
          </div>           
          <p className="text-gray-400">Initializing AI Finance Agent...</p>         
        </div>       
      </div>     
    );   
  }    
  
  // Show a warning bar but proceed with mock data if server is unavailable
  return (
    <div className="flex flex-col h-screen">
      {isMockMode && (
        <div className="bg-amber-700 text-white px-4 py-2 flex items-center justify-between">
          <div className="flex items-center">
            <AlertTriangle className="mr-2" size={16} />
            <span>
              {error || "Server unavailable - using simulated data"}
            </span>
          </div>
          <button 
            onClick={handleRetryConnection}
            className="flex items-center px-3 py-1 bg-amber-600 hover:bg-amber-500 rounded text-sm"
          >
            <RefreshCw className="mr-1" size={14} />
            Retry Connection
          </button>
        </div>
      )}
      
      <div className="flex-1">
        <MainAppLayout useMockMode={isMockMode} />
      </div>
    </div>
  );
}  

export default App;