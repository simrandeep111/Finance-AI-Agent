// api.js - Service for connecting the React frontend with the Flask backend

// Using fetch API instead of axios to avoid dependency issues
// Ensure the environment variable is set in a .env file or use the fallback value
const API_BASE_URL = process.env.REACT_APP_API_BASE_URL || 'http://localhost:5000/api';

// Flag to track if we should use mock data
let useMockData = false;

// Helper function for fetch requests with better error handling
const fetchWithTimeout = async (url, options, timeout = 15000) => {
  // Check if we're in mock mode due to previous failures
  if (useMockData) {
    throw new Error('Using mock data mode');
  }

  if (typeof AbortController === 'undefined') {
    console.warn('AbortController is not supported in this environment. Timeout will not be enforced.');
    try {
      const response = await fetch(url, options);
      if (!response.ok) {
        throw new Error(`HTTP error ${response.status}`);
      }
      return await response.json();
    } catch (error) {
      console.error('Fetch error, switching to mock data:', error);
      useMockData = true;
      throw error;
    }
  }

  const controller = new AbortController();
  const { signal } = controller;

  const timeoutId = setTimeout(() => controller.abort(), timeout);

  try {
    const response = await fetch(url, { ...options, signal });
    clearTimeout(timeoutId);

    if (!response.ok) {
      throw new Error(`HTTP error ${response.status}`);
    }

    return await response.json();
  } catch (error) {
    clearTimeout(timeoutId);
    console.error('Fetch error, switching to mock data:', error);
    useMockData = true;
    throw error;
  }
};

// Function to reset mock data flag (can be called when server might be back online)
export const resetMockDataFlag = () => {
  useMockData = false;
  return checkServerHealth()
    .then(response => {
      console.log('Server is back online, using real data');
      return true;
    })
    .catch(error => {
      console.log('Server is still unavailable, continuing with mock data');
      useMockData = true;
      return false;
    });
};

// Chat API with enhanced response handling
export const sendChatMessage = async (message, budget, conversation) => {
  try {
    if (useMockData) {
      return mockChatResponse(message, budget);
    }

    const response = await fetchWithTimeout(`${API_BASE_URL}/chat`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({
        message,
        budget,
        conversation,
      }),
    });
    return response;
  } catch (error) {
    console.error('Error sending chat message:', error);
    // Fallback to mock data
    return mockChatResponse(message, budget);
  }
};

// Enhanced stock data API with predictions, period support, and force refresh
// UPDATED: Changed default period from 1y to 1d
export const getStockData = async (symbol, period = '1d', forceRefresh = false) => {
  try {
    if (useMockData) {
      return getMockStockData(symbol, period);
    }

    // FIXED: Map frontend timeframe format to backend period format consistently
    const periodMap = {
      '1d': '1d',   // Changed from 5h to 1d - one day of data
      '1w': '5d',   // 5 days of data
      '1m': '1mo',  // One month of data
      '1y': '1y'    // One year of data
    };

    const apiPeriod = periodMap[period] || '1d'; // Default to 1d (changed from 1y)

    const url = new URL(`${API_BASE_URL}/stock/${symbol}`);
    url.searchParams.append('period', apiPeriod);

    // Add force_refresh parameter when needed
    if (forceRefresh) {
      url.searchParams.append('force_refresh', 'true');
    }

    const response = await fetchWithTimeout(url.toString(), {
      method: 'GET',
      headers: {
        'Content-Type': 'application/json',
      },
    });
    return response;
  } catch (error) {
    console.error(`Error fetching stock data for ${symbol}:`, error);
    // Fallback to mock data
    return getMockStockData(symbol, period);
  }
};

// Financial news API with enhanced search capabilities
export const getFinancialNews = async (query, maxResults = 5) => {
  try {
    if (useMockData) {
      return { news: getMockNews(query, maxResults) };
    }

    const url = new URL(`${API_BASE_URL}/news/${encodeURIComponent(query)}`);
    url.searchParams.append('max', maxResults.toString());

    const response = await fetchWithTimeout(url.toString(), {
      method: 'GET',
      headers: {
        'Content-Type': 'application/json',
      },
    });
    return response;
  } catch (error) {
    console.error('Error fetching financial news:', error);
    // Fallback to mock data
    return { news: getMockNews(query, maxResults) };
  }
};

// Combined API to fetch both stock data and news in a single request with force refresh
// UPDATED: Changed default period from 1y to 1d
export const getCombinedData = async (symbol, period = '1d', forceRefresh = false) => {
  try {
    if (useMockData) {
      const stockData = getMockStockData(symbol, period);
      const newsData = getMockNews(symbol, 5);
      return { stock_data: stockData, news: newsData };
    }

    // FIXED: Map frontend timeframe format to backend period format consistently
    const periodMap = {
      '1d': '1d',   // Changed from 5h to 1d - one day of data
      '1w': '5d',   // 5 days of data
      '1m': '1mo',  // One month of data
      '1y': '1y'    // One year of data
    };

    const apiPeriod = periodMap[period] || '1d'; // Default to 1d (changed from 1y)

    const url = new URL(`${API_BASE_URL}/combined/${symbol}`);
    url.searchParams.append('period', apiPeriod);

    // Add force_refresh parameter when needed
    if (forceRefresh) {
      url.searchParams.append('force_refresh', 'true');
    }

    const response = await fetchWithTimeout(url.toString(), {
      method: 'GET',
      headers: {
        'Content-Type': 'application/json',
      },
    });
    return response;
  } catch (error) {
    console.error(`Error fetching combined data for ${symbol}:`, error);

    // Fallback to separate mock data requests
    const stockData = getMockStockData(symbol, period);
    const newsData = getMockNews(symbol, 5);
    return { stock_data: stockData, news: newsData };
  }
};

// Health check API - improved with better error handling
export const checkServerHealth = async () => {
  try {
    if (useMockData) {
      throw new Error('Using mock data mode');
    }

    const response = await fetchWithTimeout(`${API_BASE_URL}/health`, {
      method: 'GET',
      headers: {
        'Content-Type': 'application/json',
      },
      timeout: 3000 // Use a shorter timeout for health check
    });

    return response;
  } catch (error) {
    console.error('Server health check failed:', error);
    useMockData = true;
    // Return a mock health status
    return { status: 'mock', model: 'Mock Mode Active - Server Unavailable' };
  }
};

// Enhanced mock news data with more dynamic content
const getMockNews = (query, maxResults) => {
  const today = new Date();
  const mockNews = [
    {
      title: `Latest trends for ${query}`,
      source: 'Financial Times',
      published_date: today.toISOString().split('T')[0],
      snippet: `${query} has been showing interesting movement in the market with positive indicators for long-term investors based on technical analysis.`,
      url: 'https://www.ft.com'
    },
    {
      title: `Analyst perspectives on ${query}`,
      source: 'Wall Street Journal',
      published_date: new Date(today.getTime() - 86400000).toISOString().split('T')[0],
      snippet: `Market analysts provide insights on ${query} performance and future outlook in the current economic climate, citing strong fundamentals.`,
      url: 'https://www.wsj.com'
    },
    {
      title: `${query} quarterly earnings exceed expectations`,
      source: 'CNBC',
      published_date: new Date(today.getTime() - 172800000).toISOString().split('T')[0],
      snippet: `${query} reported strong quarterly results, with revenue and earnings surpassing market expectations by 3.5%.`,
      url: 'https://www.cnbc.com'
    },
    {
      title: `Investment opportunities: Is ${query} worth adding to your portfolio?`,
      source: 'Bloomberg',
      published_date: new Date(today.getTime() - 259200000).toISOString().split('T')[0],
      snippet: `Expert analysis on whether ${query} presents a good investment opportunity in the current market conditions with rate changes expected.`,
      url: 'https://www.bloomberg.com'
    },
    {
      title: `Tech innovations driving ${query} growth`,
      source: 'TechCrunch',
      published_date: new Date(today.getTime() - 345600000).toISOString().split('T')[0],
      snippet: `${query} is leveraging AI and cloud technologies to drive growth and maintain competitive advantage in the rapidly evolving market.`,
      url: 'https://www.techcrunch.com'
    }
  ];

  return mockNews.slice(0, maxResults);
};

// Enhanced mock stock data with predictions and confidence
// UPDATED: Fixed price change display issues and improved mock data generation
export const getMockStockData = (symbol, period) => {
  // Generate some sample data based on the symbol
  const basePrice = symbol === 'AAPL' ? 175 :
                   symbol === 'MSFT' ? 410 :
                   symbol === 'GOOGL' ? 180 :
                   symbol === 'AMZN' ? 185 :
                   symbol === 'META' ? 480 : 150;

  const priceData = [];
  const now = new Date();

  // Adjust data points based on simplified periods
  const dataPoints = period === '1d' ? 78 : // Show more points for 1d (one data point per 5 min)
                    period === '1w' ? 130 :
                    period === '1m' ? 30 :
                    365; // Default to 1y

  // Generate historical data points
  for (let i = 0; i < dataPoints; i++) {
    const date = new Date(now);

    // Adjust date based on period
    if (period === '1d') {
      // For 1d, set minutes instead of days (5 minute intervals)
      date.setMinutes(date.getMinutes() - (dataPoints - i) * 5);
    } else if (period === '1w') {
      // For 1w, set hours 
      date.setHours(date.getHours() - (dataPoints - i));
    } else {
      // For other periods, set days
      date.setDate(date.getDate() - (dataPoints - i));
    }

    // Add some randomness to price
    const randomFactor = (Math.random() * 0.1) - 0.05; // -5% to +5%
    const price = basePrice * (1 + randomFactor);
    const open = price * (1 + (Math.random() * 0.02 - 0.01)); // ±1% from price
    const high = Math.max(price, open) * (1 + (Math.random() * 0.015)); // Up to 1.5% higher
    const low = Math.min(price, open) * (1 - (Math.random() * 0.015)); // Up to 1.5% lower

    // Format date based on period
    let formattedDate;
    if (period === '1d' || period === '1w') {
      formattedDate = date.toISOString().split('T')[0] + ' ' + date.toTimeString().split(' ')[0].substring(0, 5);
    } else {
      formattedDate = date.toISOString().split('T')[0];
    }

    priceData.push({
      date: formattedDate,
      price: parseFloat(price.toFixed(2)),
      open: parseFloat(open.toFixed(2)),
      high: parseFloat(high.toFixed(2)),
      low: parseFloat(low.toFixed(2)),
      volume: Math.floor(Math.random() * 5000000) + 1000000,
      isPrediction: false
    });
  }

  // Generate prediction data points
  const predictionDays = 30; // Always generate 30 days of predictions
  const lastPrice = priceData[priceData.length - 1].price;
  const trend = Math.random() > 0.5 ? 1 : -1; // Random trend direction
  const trendStrength = Math.random() * 0.2 + 0.01; // 1% to 21% total change

  for (let i = 1; i <= predictionDays; i++) {
    const date = new Date(now);
    
    // Adjust prediction dates based on the period
    if (period === '1d') {
      date.setMinutes(date.getMinutes() + i * 5);
    } else if (period === '1w') {
      date.setHours(date.getHours() + i);
    } else {
      date.setDate(date.getDate() + i);
    }

    // Create a trend with some random noise
    const trendFactor = (1 + (trend * trendStrength * (i / predictionDays)));
    const randomNoise = (Math.random() * 0.04) - 0.02; // ±2% daily noise
    const predictedPrice = lastPrice * trendFactor * (1 + randomNoise);
    
    // Format date based on period
    let formattedDate;
    if (period === '1d' || period === '1w') {
      formattedDate = date.toISOString().split('T')[0] + ' ' + date.toTimeString().split(' ')[0].substring(0, 5);
    } else {
      formattedDate = date.toISOString().split('T')[0];
    }

    priceData.push({
      date: formattedDate,
      price: parseFloat(predictedPrice.toFixed(2)),
      isPrediction: true
    });
  }

  // Calculate change data
  const latestPrice = priceData.filter(p => !p.isPrediction)[priceData.filter(p => !p.isPrediction).length - 1].price;
  const prevPrice = priceData.filter(p => !p.isPrediction)[priceData.filter(p => !p.isPrediction).length - 2]?.price || latestPrice;
  
  // FIXED: Ensure price_change and price_change_pct are properly formatted with correct precision
  const priceChange = parseFloat((latestPrice - prevPrice).toFixed(2));
  const priceChangePct = parseFloat(((priceChange / prevPrice) * 100).toFixed(2));

  // Calculate prediction confidence based on symbol
  const predictionConfidence = parseFloat((0.4 + Math.random() * 0.5).toFixed(2)); // 40% to 90%

  return {
    symbol,
    company_name: symbol === 'AAPL' ? 'Apple Inc.' :
                 symbol === 'MSFT' ? 'Microsoft Corporation' :
                 symbol === 'GOOGL' ? 'Alphabet Inc.' :
                 symbol === 'AMZN' ? 'Amazon.com Inc.' :
                 symbol === 'META' ? 'Meta Platforms Inc.' : 'Tesla Inc.',
    current_price: latestPrice,
    price_change: priceChange,
    price_change_pct: priceChangePct,
    volume: Math.floor(Math.random() * 5000000) + 1000000,
    market_cap: latestPrice * (Math.floor(Math.random() * 1000000000) + 500000000),
    pe_ratio: parseFloat((Math.random() * 30 + 10).toFixed(2)),
    price_data: priceData,
    rsi: parseFloat((Math.random() * 70 + 20).toFixed(2)),
    sector: symbol === 'AAPL' || symbol === 'MSFT' ? 'Technology' :
           symbol === 'GOOGL' || symbol === 'META' ? 'Communication Services' :
           symbol === 'AMZN' ? 'Consumer Cyclical' : 'Automotive',
    prediction_confidence: predictionConfidence,
    description: `This is a sample description for ${symbol}. In a real application, this would contain detailed information about the company, its business model, and recent developments.`
  };
};

// Enhanced mock chat responses with predictions
export const mockChatResponse = (message, budget) => {
  // Make sure to create the timestamp for the conversation history
  const timestamp = new Date().toISOString();

  // Extract any stock symbols mentioned in the message
  const stockSymbols = ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'META', 'TSLA'];
  const mentionedSymbol = stockSymbols.find(symbol => message.toUpperCase().includes(symbol));
  
  // Extract potential time periods - simplified to only key periods
  let period = '1d'; // Default period changed to 1d
  if (message.toLowerCase().includes('week')) {
    period = '1w';
  } else if (message.toLowerCase().includes('month')) {
    period = '1m';
  } else if (message.toLowerCase().includes('year')) {
    period = '1y';
  }

  let responseContent;
  let stockData = null;
  let news = null;

  // Determine what kind of response to generate based on message content
  if (message.toLowerCase().includes('stock') || mentionedSymbol) {
    // Stock query
    const symbol = mentionedSymbol || 'AAPL';
    stockData = getMockStockData(symbol, period);

    // Add prediction insights based on the mock data
    const historicalData = stockData.price_data.filter(p => !p.isPrediction);
    const predictionData = stockData.price_data.filter(p => p.isPrediction);

    // FIX: Ensure price changes are displayed correctly
    const priceChangeStr = `$${stockData.price_change.toFixed(2)}`;
    const priceChangePctStr = `(${stockData.price_change_pct.toFixed(2)}%)`;

    let predictionInsight = "";
    if (predictionData.length > 0) {
      const firstPred = predictionData[0].price;
      const lastPred = predictionData[predictionData.length - 1].price;
      const predChangePercent = ((lastPred - firstPred) / firstPred * 100).toFixed(2);

      predictionInsight = `\n\nBased on our AI prediction model (${Math.round(stockData.prediction_confidence * 100)}% confidence), ${symbol} is projected to ${predChangePercent > 0 ? 'rise' : 'fall'} by approximately ${Math.abs(predChangePercent)}% over the next 30 days. `;

      // Add technical analysis insight
      if (stockData.rsi > 70) {
        predictionInsight += `With an RSI of ${stockData.rsi}, the stock appears overbought, suggesting potential for a price correction.`;
      } else if (stockData.rsi < 30) {
        predictionInsight += `With an RSI of ${stockData.rsi}, the stock appears oversold, which might present a buying opportunity.`;
      } else {
        predictionInsight += `Technical indicators including an RSI of ${stockData.rsi} suggest a neutral to ${predChangePercent > 0 ? 'positive' : 'negative'} outlook.`;
      }
    }

    news = getMockNews(symbol, 2);
    const newsInsight = `\n\nRecent news: ${news[0].title} reported by ${news[0].source}.`;

    responseContent = `Based on my analysis, ${stockData.company_name} (${symbol}) is currently trading at $${stockData.current_price.toFixed(2)}, with a ${stockData.price_change >= 0 ? 'gain' : 'loss'} of ${priceChangeStr} ${priceChangePctStr} ${stockData.price_change >= 0 ? 'up' : 'down'}.${predictionInsight}${newsInsight}`;

  } else if (message.toLowerCase().includes('invest') || message.toLowerCase().includes('portfolio') || message.toLowerCase().includes('buy')) {
    // Investment advice
    const percentage = Math.floor(Math.random() * 25) + 5;
    const investmentAmount = (budget * percentage / 100).toFixed(2);

    responseContent = `Looking at your investment budget of $${budget.toLocaleString()}, I would recommend allocating about ${percentage}% (approximately $${Number(investmentAmount).toLocaleString()}) to diversified ETFs that track major indices. This provides a good balance of growth potential and risk management. The remaining funds could be split between individual stocks with strong fundamentals and bonds for stability.`;

    // Add some stock suggestions
    const stockPicks = [];
    const allStocks = ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'META', 'TSLA', 'NVDA', 'JPM', 'V', 'JNJ'];
    for (let i = 0; i < 3; i++) {
      const randomIndex = Math.floor(Math.random() * allStocks.length);
      stockPicks.push(allStocks.splice(randomIndex, 1)[0]);
    }

    responseContent += `\n\nBased on current market conditions, you might consider looking at these stocks: ${stockPicks.join(', ')}.`;

  } else if (message.toLowerCase().includes('news')) {
    // News query
    const searchTerm = mentionedSymbol || 'market trends';
    news = getMockNews(searchTerm, 3);

    responseContent = `Here are some recent financial news items that might interest you:\n\n1. ${news[0].title} (Source: ${news[0].source}, ${news[0].published_date}): ${news[0].snippet}\n\n2. ${news[1].title} (Source: ${news[1].source}, ${news[1].published_date}): ${news[1].snippet}`;

    if (mentionedSymbol) {
      // Add market sentiment analysis based on news
      const sentiment = Math.random() > 0.5 ? 'positive' : 'negative';
      responseContent += `\n\nAccording to recent coverage from ${news[0].source} and ${news[1].source}, overall market sentiment for ${mentionedSymbol} appears to be ${sentiment}.`;
    }

  } else {
    // General finance question with enhanced AI analysis
    const responses = [
      `When analyzing your financial situation, it's important to consider both short-term needs and long-term goals. With a budget of $${budget.toLocaleString()}, you have several options for investment and savings.`,
      `Financial planning involves balancing risk and reward. For someone with $${budget.toLocaleString()} to invest, I'd recommend a diversified approach that includes stocks, bonds, and possibly real estate investment trusts (REITs).`,
      `Market conditions are currently showing mixed signals. Some sectors are experiencing growth while others face challenges. For your budget of $${budget.toLocaleString()}, a balanced approach would be prudent.`,
      `When considering your financial future, remember that consistency often outperforms timing the market. With $${budget.toLocaleString()}, regular contributions to a diversified portfolio can build substantial wealth over time.`
    ];

    responseContent = responses[Math.floor(Math.random() * responses.length)];

    // Add some AI-powered insight
    const marketInsights = [
      "Based on current economic indicators, the technology sector continues to show strong potential despite valuation concerns.",
      "Recent Federal Reserve policies suggest interest rates may stabilize, which could be favorable for growth stocks in the coming months.",
      "Market analysis indicates defensive sectors like utilities and consumer staples may offer stability in the current environment.",
      "AI-powered predictive models indicate potential market volatility ahead, suggesting a more conservative allocation might be prudent in the short term."
    ];

    responseContent += `\n\n${marketInsights[Math.floor(Math.random() * marketInsights.length)]}`;
  }

  // Create the response object
  const response = {
    message: responseContent,
    conversation: [
      { role: 'user', content: message },
      { role: 'assistant', content: responseContent }
    ]
  };

  // Add stock data if available
  if (stockData) {
    response.stock_data = stockData;
  }

  // Add news if available
  if (news) {
    response.news = news;
  }

  return response;
};

// Default export for all API functions
export default {
  sendChatMessage,
  getStockData,
  getFinancialNews,
  getCombinedData,
  checkServerHealth,
  resetMockDataFlag,
  // Mock functions for development when backend is not available
  getMockStockData,
  mockChatResponse
};