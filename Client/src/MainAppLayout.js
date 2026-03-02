import React, { useState, useEffect, useRef, useCallback } from 'react';
import {
  Sparkles, TrendingUp, ChevronDown, DollarSign, Search,
  BarChart2, Eye, RotateCw, Settings, AlertTriangle, Square, GripVertical
} from 'lucide-react';
import { AreaChart } from './components/CandlestickChart';
import { sendChatMessage, getStockData, getFinancialNews } from './services/api';

const MainAppLayout = ({ useMockMode = false }) => {
  // State management
  const [activeTab, setActiveTab] = useState('dashboard');
  const [chatMessages, setChatMessages] = useState([
    { role: 'assistant', content: "Hello! I'm your AI Finance Assistant. What would you like to know about today?" }
  ]);
  const [inputMessage, setInputMessage] = useState('');
  const [isTyping, setIsTyping] = useState(false);
  const [currentResponse, setCurrentResponse] = useState('');
  const [selectedStock, setSelectedStock] = useState('AAPL');
  const [stockData, setStockData] = useState(null);
  const [candleData, setCandleData] = useState([]);
  const [timeframe, setTimeframe] = useState('1m');
  const [budget, setBudget] = useState(10000);
  const [newsItems, setNewsItems] = useState([]);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState(null);
  const [searchQuery, setSearchQuery] = useState('');
  const [lastRefreshed, setLastRefreshed] = useState(null);
  const [isRefreshing, setIsRefreshing] = useState(false);
  const [chatWidth, setChatWidth] = useState(384); // 384px is w-96 in Tailwind
  const [isDragging, setIsDragging] = useState(false);
  const [abortController, setAbortController] = useState(null);

  const chatContainerRef = useRef(null);
  const resizeRef = useRef(null);

  // Format message with proper numbering for list items
  const formatMessageContent = (content) => {
    // Check if content contains numbered lists or bullet points
    const lines = content.split('\n');
    let inNumberedList = false;
    let formattedContent = [];
    
    lines.forEach((line, index) => {
      // Check if line starts with a number followed by a period
      if (/^\d+\./.test(line.trim())) {
        if (!inNumberedList) {
          inNumberedList = true;
          formattedContent.push(''); // Add space before list
        }
        // Ensure proper spacing for numbered items
        const match = line.match(/^(\d+\.)(.+)/);
        if (match) {
          formattedContent.push(`${match[1]} ${match[2].trim()}`);
        }
      } else if (inNumberedList) {
        // Check if this line should be part of the previous item
        if (line.trim().length > 0 && !line.startsWith('-') && !line.startsWith('•')) {
          // Continue the previous item on the next line
          formattedContent[formattedContent.length - 1] += ' ' + line.trim();
        } else {
          inNumberedList = false;
          formattedContent.push(line);
        }
      } else {
        formattedContent.push(line);
      }
    });
    
    return formattedContent.join('\n');
  };

  // Handle resizing
  useEffect(() => {
    const handleMouseMove = (e) => {
      if (isDragging) {
        const newWidth = window.innerWidth - e.clientX;
        // Set minimum and maximum width constraints
        if (newWidth >= 300 && newWidth <= 800) {
          setChatWidth(newWidth);
        }
      }
    };

    const handleMouseUp = () => {
      setIsDragging(false);
    };

    if (isDragging) {
      document.addEventListener('mousemove', handleMouseMove);
      document.addEventListener('mouseup', handleMouseUp);
    }

    return () => {
      document.removeEventListener('mousemove', handleMouseMove);
      document.removeEventListener('mouseup', handleMouseUp);
    };
  }, [isDragging]);

  // Stop message generation
  const handleStopGeneration = () => {
    if (abortController) {
      abortController.abort();
      setIsTyping(false);
      const partialMessage = currentResponse.trim();
      if (partialMessage) {
        setChatMessages(prev => [...prev, { role: 'assistant', content: partialMessage }]);
      }
      setCurrentResponse('');
      setAbortController(null);
    }
  };

  // Fetch initial stock data
  const fetchInitialData = useCallback(async (forceRefresh = false) => {
    try {
      setIsLoading(true);
      setError(null);

      const stockResponse = await getStockData(selectedStock, timeframe, forceRefresh);
      setStockData(stockResponse);
      setLastRefreshed(new Date());

      if (stockResponse && stockResponse.price_data) {
        const transformed = stockResponse.price_data.map(item => ({
          date: item.date,
          open: item.price * 0.995,
          high: item.price * 1.01,
          low: item.price * 0.99,
          close: item.price,
          volume: item.volume,
          isPrediction: item.isPrediction
        }));
        setCandleData(transformed);
      }

      const newsResponse = await getFinancialNews(selectedStock, 5);
      if (newsResponse && newsResponse.news) {
        setNewsItems(newsResponse.news);
      }

      setIsLoading(false);
    } catch (err) {
      console.error('Error fetching initial data:', err);
      setError('Failed to load some data. Using available information.');
      setIsLoading(false);
    }
  }, [selectedStock, timeframe]);
  
  useEffect(() => {
    fetchInitialData();
  }, [fetchInitialData]);

  useEffect(() => {
    if (chatContainerRef.current) {
      chatContainerRef.current.scrollTop = chatContainerRef.current.scrollHeight;
    }
  }, [chatMessages, isTyping, currentResponse]);

  // Handle search form submission
  const handleSearchSubmit = (e) => {
    e.preventDefault();
    if (searchQuery.trim()) {
      const symbols = ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'META', 'TSLA', 'NVDA'];
      const words = searchQuery.toUpperCase().split(/\s+/);
      const matchedSymbol = words.find(word => symbols.includes(word));

      if (matchedSymbol) {
        handleStockChange(matchedSymbol);
      } else {
        const companyNames = {
          'APPLE': 'AAPL', 'MICROSOFT': 'MSFT', 'GOOGLE': 'GOOGL',
          'AMAZON': 'AMZN', 'META': 'META', 'FACEBOOK': 'META',
          'TESLA': 'TSLA', 'NVIDIA': 'NVDA'
        };

        let found = false;
        for (const [company, symbol] of Object.entries(companyNames)) {
          if (searchQuery.toUpperCase().includes(company)) {
            handleStockChange(symbol);
            found = true;
            break;
          }
        }

        if (!found) {
          setError(`Could not find a matching stock for "${searchQuery}". Try popular stocks below.`);
        }
      }
    }
  };

  // Handle message submission
  const handleSendMessage = async (e) => {
    e.preventDefault();
    if (!inputMessage.trim()) return;

    const newMessages = [...chatMessages, { role: 'user', content: inputMessage }];
    setChatMessages(newMessages);
    setInputMessage('');

    // Create new abort controller for this request
    const controller = new AbortController();
    setAbortController(controller);

    try {
      setIsTyping(true);
      setError(null);

      // Stock symbol detection logic
      const stockSymbols = ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'META', 'TSLA', 'NVDA'];
      const uppercaseInput = inputMessage.toUpperCase();
      let detectedSymbol = null;

      for (const symbol of stockSymbols) {
        if (uppercaseInput.includes(symbol)) {
          detectedSymbol = symbol;
          break;
        }
      }

      if (!detectedSymbol) {
        const companyNames = {
          'TESLA': 'TSLA', 'APPLE': 'AAPL', 'MICROSOFT': 'MSFT',
          'GOOGLE': 'GOOGL', 'AMAZON': 'AMZN', 'NVIDIA': 'NVDA'
        };
        for (const [company, symbol] of Object.entries(companyNames)) {
          if (uppercaseInput.includes(company)) {
            detectedSymbol = symbol;
            break;
          }
        }
      }

      if (detectedSymbol) {
        try {
          getStockData(detectedSymbol, timeframe, false).then(stockResponse => {
            if (stockResponse) {
              setStockData(stockResponse);
              setSelectedStock(detectedSymbol);
              if (stockResponse.price_data) {
                const transformed = stockResponse.price_data.map(item => ({
                  date: item.date,
                  open: item.price * 0.995,
                  high: item.price * 1.01,
                  low: item.price * 0.99,
                  close: item.price,
                  volume: item.volume,
                  isPrediction: item.isPrediction
                }));
                setCandleData(transformed);
              }
            }
          });
        } catch (stockError) {
          console.error('Error preloading stock data:', stockError);
        }
      }

      const response = await sendChatMessage(inputMessage, budget, newMessages, controller.signal);

      if (response?.message) {
        let text = formatMessageContent(response.message); // Format the message content
        let i = 0;
        const typing = setInterval(() => {
          setCurrentResponse(text.substring(0, i));
          i++;
          if (response.news) {
            response.news.forEach(newsItem => {
              const titleNoSource = new RegExp(`${newsItem.title}(?!.*\\(Source: ${newsItem.source}\\))`, 'g');
              text = text.replace(titleNoSource, `${newsItem.title} (Source: ${newsItem.source})`);
            });
          }
          if (i > text.length) {
            clearInterval(typing);
            setIsTyping(false);
            setChatMessages([...newMessages, { role: 'assistant', content: text }]);
            setCurrentResponse('');
            setAbortController(null);

            if (response.stock_data && response.stock_data.price_data) {
              const transformed = response.stock_data.price_data.map(item => ({
                date: item.date,
                open: item.price * 0.995,
                high: item.price * 1.01,
                low: item.price * 0.99,
                close: item.price,
                volume: item.volume
              }));
              setCandleData(transformed);
              setStockData(response.stock_data);
              setSelectedStock(response.stock_data.symbol);
            }
          }
        }, 15);
      }
    } catch (err) {
      if (err.name === 'AbortError') {
        console.log('Chat message generation stopped by user');
      } else {
        console.error('Error sending message:', err);
        setIsTyping(false);
        setChatMessages([...newMessages, { role: 'assistant', content: 'I apologize for the technical difficulty. Let me try to answer directly.' }]);
      }
      setAbortController(null);
    }
  };

  // Handle stock change
  const handleStockChange = async (symbol, forceRefresh = false) => {
    setSelectedStock(symbol);
    setIsLoading(true);
    setError(null);

    try {
      const stockResponse = await getStockData(symbol, timeframe, forceRefresh);
      setStockData(stockResponse);
      setLastRefreshed(new Date());

      if (stockResponse?.price_data) {
        const transformed = stockResponse.price_data.map(item => ({
          date: item.date,
          open: item.price * 0.995,
          high: item.price * 1.01,
          low: item.price * 0.99,
          close: item.price,
          volume: item.volume,
          isPrediction: item.isPrediction
        }));
        setCandleData(transformed);
      }

      const newsResponse = await getFinancialNews(symbol, 5);
      if (newsResponse?.news) setNewsItems(newsResponse.news);

      setIsLoading(false);
    } catch (err) {
      console.error(`Error fetching data for ${symbol}:`, err);
      setError(`Some data for ${symbol} could not be loaded.`);
      setIsLoading(false);
    }
  };

  // Handle timeframe change
  const handleTimeframeChange = async (period) => {
    setTimeframe(period);
    setIsLoading(true);
    setError(null);

    try {
      const stockResponse = await getStockData(selectedStock, period, true);
      setStockData(stockResponse);
      setLastRefreshed(new Date());

      if (stockResponse?.price_data) {
        const transformed = stockResponse.price_data.map(item => ({
          date: item.date,
          open: item.price * 0.995,
          high: item.price * 1.01,
          low: item.price * 0.99,
          close: item.price,
          volume: item.volume,
          isPrediction: item.isPrediction
        }));
        setCandleData(transformed);
      }
      setIsLoading(false);
    } catch (err) {
      console.error(`Error fetching data for timeframe ${period}:`, err);
      setError('Failed to load data for selected timeframe.');
      setIsLoading(false);
    }
  };

  // Handle refresh button click
  const handleRefreshData = () => {
    setIsRefreshing(true);
    handleStockChange(selectedStock, true).finally(() => {
      setIsRefreshing(false);
    });
  };

  return (
    <div className="flex flex-col h-screen bg-gray-900 text-gray-100">
      {/* Header */}
      <header className="bg-gray-800 px-6 py-4 shadow-lg border-b border-gray-700">
        <div className="flex items-center justify-between">
          <div className="flex items-center">
            <Sparkles className="text-blue-400 mr-2" />
            <h1 className="text-xl font-bold bg-clip-text text-transparent bg-gradient-to-r from-blue-400 to-purple-500">
              Market Research AI Agent
            </h1>
            {useMockMode && (
              <div className="ml-4 px-2 py-1 bg-amber-600 text-xs rounded-md flex items-center">
                <AlertTriangle size={12} className="mr-1" />
                Simulation Mode
              </div>
            )}
          </div>
          <div className="flex items-center space-x-4">
            {isLoading && (
              <div className="flex items-center text-blue-400">
                <RotateCw className="animate-spin mr-2" size={16} />
                <span className="text-sm">Loading...</span>
              </div>
            )}
            <button
              className="p-2 rounded-full hover:bg-gray-700 transition-all"
              onClick={handleRefreshData}
              disabled={isRefreshing}
              title="Refresh data"
            >
              <RotateCw size={20} className={isRefreshing ? "animate-spin text-blue-400" : ""} />
            </button>
            <div className="text-xs text-gray-400">
              {lastRefreshed && `Last updated: ${lastRefreshed.toLocaleTimeString()}`}
            </div>
            <button className="p-2 rounded-full hover:bg-gray-700 transition-all">
              <Settings size={20} />
            </button>
          </div>
        </div>
      </header>

      {/* Error message */}
      {error && (
        <div className="bg-red-800 bg-opacity-30 px-6 py-2 text-sm flex items-center">
          <AlertTriangle size={16} className="text-red-400 mr-2" />
          <span>{error}</span>
        </div>
      )}

      {/* Main Content */}
      <div className="flex flex-1 overflow-hidden">
        {/* Left Sidebar Navigation */}
        <div className="w-16 bg-gray-800 flex flex-col items-center py-6 border-r border-gray-700">
          <button
            className={`p-3 rounded-lg mb-4 ${activeTab === 'dashboard' ? 'bg-blue-500 text-white' : 'text-gray-400 hover:text-white hover:bg-gray-700'}`}
            onClick={() => setActiveTab('dashboard')}
          >
            <BarChart2 size={20} />
          </button>
          <button
            className={`p-3 rounded-lg mb-4 ${activeTab === 'news' ? 'bg-blue-500 text-white' : 'text-gray-400 hover:text-white hover:bg-gray-700'}`}
            onClick={() => setActiveTab('news')}
          >
            <Eye size={20} />
          </button>
          <button
            className={`p-3 rounded-lg mb-4 ${activeTab === 'search' ? 'bg-blue-500 text-white' : 'text-gray-400 hover:text-white hover:bg-gray-700'}`}
            onClick={() => setActiveTab('search')}
          >
            <Search size={20} />
          </button>
          <button
            className={`p-3 rounded-lg mb-4 ${activeTab === 'portfolio' ? 'bg-blue-500 text-white' : 'text-gray-400 hover:text-white hover:bg-gray-700'}`}
            onClick={() => setActiveTab('portfolio')}
          >
            <DollarSign size={20} />
          </button>
        </div>

        {/* Main Content Area */}
        <div className="flex-1 flex overflow-hidden">
          {/* Left Content */}
          <div className="flex-1 p-6 overflow-y-auto">
            {activeTab === 'dashboard' && (
              <div>
                <div className="mb-6">
                  <div className="flex justify-between items-center mb-4">
                    <div>
                      <h2 className="text-2xl font-semibold">{stockData?.symbol || selectedStock}</h2>
                      <div className="flex items-center">
                        <span className="text-lg font-medium">${stockData?.current_price.toFixed(2) || '0.00'}</span>
                        {stockData && (
                          <span className={`ml-2 flex items-center ${stockData.price_change >= 0 ? 'text-green-400' : 'text-red-400'}`}>
                            {stockData.price_change >= 0 ? <TrendingUp size={16} className="mr-1" /> : <ChevronDown size={16} className="mr-1" />}
                            {stockData.price_change >= 0 ? '+' : ''}{stockData.price_change} ({stockData.price_change_pct}%)
                          </span>
                        )}
                      </div>
                    </div>
                    <div className="flex space-x-2">
                      {['1d', '1w', '1m', '1y'].map(period => (
                        <button
                          key={period}
                          className={`px-3 py-1 ${timeframe === period ? 'bg-blue-600' : 'bg-gray-700'} rounded-md hover:bg-gray-600`}
                          onClick={() => handleTimeframeChange(period)}
                        >
                          {period.toUpperCase()}
                        </button>
                      ))}
                    </div>
                  </div>

                  {/* Chart */}
                  <div className="mb-6" style={{ height: '400px' }}>
                    {candleData.length > 0 ? (
                      <AreaChart
                        data={candleData}
                        priceChange={stockData?.price_change || 0}
                      />
                    ) : (
                      <div className="flex items-center justify-center h-full bg-gray-800 rounded-xl border border-gray-700">
                        <p className="text-gray-400">
                          {isLoading ? 'Loading chart...' : 'No chart data'}
                        </p>
                      </div>
                    )}
                  </div>

                  {/* Stock Info */}
                  {stockData && (
                    <div className="grid grid-cols-1 md:grid-cols-3 gap-4 mb-6">
                      <div className="bg-gray-800 p-4 rounded-xl border border-gray-700">
                        <h3 className="text-sm text-gray-400 mb-1">Market Cap</h3>
                        <p className="text-xl font-semibold">
                          ${stockData.market_cap ? (stockData.market_cap / 1e9).toFixed(2) + 'B' : 'N/A'}
                        </p>
                      </div>
                      <div className="bg-gray-800 p-4 rounded-xl border border-gray-700">
                        <h3 className="text-sm text-gray-400 mb-1">P/E Ratio</h3>
                        <p className="text-xl font-semibold">
                          {stockData.pe_ratio?.toFixed(2) || 'N/A'}
                        </p>
                      </div>
                      <div className="bg-gray-800 p-4 rounded-xl border border-gray-700">
                        <h3 className="text-sm text-gray-400 mb-1">RSI</h3>
                        <p className="text-xl font-semibold">
                          {stockData.rsi?.toFixed(2) || 'N/A'}
                        </p>
                      </div>
                    </div>
                  )}

                  {/* Company Description */}
                  {stockData?.description && (
                    <div className="bg-gray-800 p-4 rounded-xl border border-gray-700">
                      <h3 className="text-lg font-medium mb-2">About {stockData.company_name}</h3>
                      <p className="text-gray-300 text-sm">
                        {stockData.description.substring(0, 300) + (stockData.description.length > 300 ? '...' : '')}
                      </p>
                    </div>
                  )}
                </div>
              </div>
            )}

            {activeTab === 'news' && (
              <div>
                <h2 className="text-2xl font-semibold mb-4">Financial News</h2>
                {newsItems.length > 0 ? (
                  <div className="space-y-4">
                    {newsItems.map((news, index) => (
                      <div key={index} className="bg-gray-800 p-4 rounded-xl border border-gray-700">
                        <h3 className="text-lg font-medium">{news.title}</h3>
                        <div className="flex items-center text-sm my-1">
                          <span className="text-blue-400 font-medium">Source: {news.source}</span>
                          <span className="mx-2 text-gray-400">•</span>
                          <span className="text-gray-400">{news.published_date}</span>
                        </div>
                        <p className="text-gray-300">{news.snippet}</p>
                        <a
                          href={news.url}
                          target="_blank"
                          rel="noopener noreferrer"
                          className="text-blue-400 text-sm hover:underline mt-2 inline-block"
                        >
                          Read more at {news.source}
                        </a>
                      </div>
                    ))}
                  </div>
                ) : (
                  <div className="bg-gray-800 p-4 rounded-xl border border-gray-700 text-center py-8">
                    <p className="text-gray-400">
                      {isLoading ? 'Loading news...' : 'No news available'}
                    </p>
                  </div>
                )}
              </div>
            )}

            {activeTab === 'search' && (
              <div>
                <h2 className="text-2xl font-semibold mb-4">Search Stocks</h2>
                <div className="bg-gray-800 p-4 rounded-xl border border-gray-700 mb-6">
                  <form onSubmit={handleSearchSubmit} className="flex items-center bg-gray-700 rounded-lg px-3 py-2">
                    <Search size={20} className="text-gray-400 mr-2" />
                    <input
                      type="text"
                      value={searchQuery}
                      onChange={(e) => setSearchQuery(e.target.value)}
                      placeholder="Search stocks..."
                      className="flex-1 bg-transparent outline-none"
                    />
                    <button
                      type="submit"
                      className="ml-2 p-2 bg-blue-600 rounded-lg hover:bg-blue-500"
                    >
                      Search
                    </button>
                  </form>
                </div>

                <h3 className="text-lg font-medium mb-3">Popular Stocks</h3>
                <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                  {['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'META', 'TSLA', 'NVDA'].map(symbol => (
                    <div
                      key={symbol}
                      className="bg-gray-800 p-4 rounded-xl border border-gray-700 cursor-pointer hover:bg-gray-750"
                      onClick={() => handleStockChange(symbol)}
                    >
                      <div className="flex justify-between items-center">
                        <div>
                          <h4 className="font-medium">{symbol}</h4>
                          <p className="text-sm text-gray-400">
                            {symbol === 'AAPL' ? 'Apple Inc.' :
                              symbol === 'MSFT' ? 'Microsoft' :
                                symbol === 'GOOGL' ? 'Alphabet' :
                                  symbol === 'AMZN' ? 'Amazon' :
                                    symbol === 'META' ? 'Meta' :
                                      symbol === 'TSLA' ? 'Tesla' : 'NVIDIA'}
                          </p>
                        </div>
                        <div className={`font-medium ${Math.random() > 0.5 ? 'text-green-400' : 'text-red-400'}`}>
                          ${(100 + Math.random() * 900).toFixed(2)}
                        </div>
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            )}

            {activeTab === 'portfolio' && (
              <div>
                <h2 className="text-2xl font-semibold mb-4">Investment Portfolio</h2>
                <div className="bg-gray-800 p-4 rounded-xl border border-gray-700 mb-6">
                  <h3 className="text-lg font-medium mb-3">Budget</h3>
                  <div className="flex items-center justify-between">
                    <input
                      type="range"
                      min="1000"
                      max="100000"
                      step="1000"
                      value={budget}
                      onChange={(e) => setBudget(parseInt(e.target.value))}
                      className="w-full mr-4"
                    />
                    <span className="text-xl font-semibold">${budget.toLocaleString()}</span>
                  </div>
                </div>

                <div className="bg-gray-800 p-4 rounded-xl border border-gray-700 mb-6">
                  <h3 className="text-lg font-medium mb-3">Allocation</h3>
                  <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
                    <div className="bg-gray-700 p-3 rounded-lg">
                      <p className="text-gray-400 text-sm">Stocks</p>
                      <p className="text-xl font-semibold">60%</p>
                      <p className="text-green-400">${(budget * 0.6).toLocaleString()}</p>
                    </div>
                    <div className="bg-gray-700 p-3 rounded-lg">
                      <p className="text-gray-400 text-sm">Bonds</p>
                      <p className="text-xl font-semibold">30%</p>
                      <p className="text-green-400">${(budget * 0.3).toLocaleString()}</p>
                    </div>
                    <div className="bg-gray-700 p-3 rounded-lg">
                      <p className="text-gray-400 text-sm">Cash</p>
                      <p className="text-xl font-semibold">10%</p>
                      <p className="text-green-400">${(budget * 0.1).toLocaleString()}</p>
                    </div>
                  </div>
                </div>

                <div className="bg-gray-800 p-4 rounded-xl border border-gray-700">
                  <h3 className="text-lg font-medium mb-3">Top Picks</h3>
                  <div className="overflow-x-auto">
                    <table className="w-full">
                      <thead>
                        <tr className="text-left border-b border-gray-700">
                          <th className="pb-2">Symbol</th>
                          <th className="pb-2">Allocation</th>
                          <th className="pb-2">Shares</th>
                          <th className="pb-2">Price</th>
                          <th className="pb-2">Total</th>
                        </tr>
                      </thead>
                      <tbody>
                        <tr className="border-b border-gray-700">
                          <td className="py-3">AAPL</td>
                          <td>15%</td>
                          <td>5</td>
                          <td>$174.50</td>
                          <td>$872.50</td>
                        </tr>
                        <tr className="border-b border-gray-700">
                          <td className="py-3">MSFT</td>
                          <td>20%</td>
                          <td>4</td>
                          <td>$415.30</td>
                          <td>$1,661.20</td>
                        </tr>
                        <tr className="border-b border-gray-700">
                          <td className="py-3">GOOGL</td>
                          <td>15%</td>
                          <td>7</td>
                          <td>$178.85</td>
                          <td>$1,251.95</td>
                        </tr>
                      </tbody>
                    </table>
                  </div>
                </div>
              </div>
            )}
          </div>

          {/* Resizable handle */}
          <div
            ref={resizeRef}
            className="w-1 bg-gray-700 hover:bg-blue-500 cursor-ew-resize flex items-center justify-center hover:w-2 transition-all group"
            onMouseDown={() => setIsDragging(true)}
          >
            <GripVertical size={16} className="text-gray-400 group-hover:text-white" />
          </div>

          {/* Right Chat Sidebar */}
          <div 
            className="flex flex-col bg-gray-800 border-l border-gray-700"
            style={{ width: `${chatWidth}px` }}
          >
            <div className="flex-1 overflow-y-auto p-4" ref={chatContainerRef}>
              {chatMessages.map((message, index) => (
                <div
                  key={index}
                  className={`mb-4 ${message.role === 'user' ? 'text-right' : ''}`}
                >
                  <div
                    className={`inline-block p-3 rounded-lg max-w-[85%] whitespace-pre-wrap ${
                      message.role === 'user'
                        ? 'bg-blue-600 text-white rounded-tr-none'
                        : 'bg-gray-700 text-white rounded-tl-none'
                    }`}
                  >
                    {message.content}
                  </div>
                </div>
              ))}
              {isTyping && (
                <div className="mb-4">
                  <div className="inline-block p-3 rounded-lg max-w-[85%] bg-gray-700 text-white rounded-tl-none whitespace-pre-wrap">
                    {currentResponse}
                    <span className="inline-block w-2 h-4 bg-blue-400 ml-1 animate-pulse"></span>
                  </div>
                </div>
              )}
            </div>

            {/* Chat Input */}
            <form onSubmit={handleSendMessage} className="p-4 border-t border-gray-700 flex-shrink-0">
              <div className="flex items-center bg-gray-700 rounded-lg px-3 py-2">
                <input
                  type="text"
                  value={inputMessage}
                  onChange={(e) => setInputMessage(e.target.value)}
                  placeholder="Ask financial questions..."
                  className="flex-1 bg-transparent outline-none"
                  disabled={isTyping}
                />
                {isTyping ? (
                  <button
                    type="button"
                    onClick={handleStopGeneration}
                    className="ml-2 p-2 bg-red-600 rounded-full hover:bg-red-500"
                    title="Stop generation"
                  >
                    <Square size={16} className="text-white" />
                  </button>
                ) : (
                  <button
                    type="submit"
                    className="ml-2 p-2 bg-blue-600 rounded-full hover:bg-blue-500"
                    disabled={isTyping}
                  >
                    <svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                      <line x1="22" y1="2" x2="11" y2="13"></line>
                      <polygon points="22 2 15 22 11 13 2 9 22 2"></polygon>
                    </svg>
                  </button>
                )}
              </div>
              <div className="mt-2">
                <label className="text-xs text-gray-400">Budget</label>
                <div className="flex items-center">
                  <input
                    type="range"
                    min="1000"
                    max="100000"
                    step="1000"
                    value={budget}
                    onChange={(e) => setBudget(parseInt(e.target.value))}
                    className="w-full mr-2"
                  />
                  <span className="text-sm">${budget.toLocaleString()}</span>
                </div>
              </div>
            </form>
          </div>
        </div>
      </div>
    </div>
  );
};

export default MainAppLayout;