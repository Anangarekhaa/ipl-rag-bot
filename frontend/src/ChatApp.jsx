import React, { useState, useRef, useEffect } from "react";
import "./ChatApp.css";
import botAvatar from "./bot-image.jpg"; // Your bot avatar

const ChatApp = () => {
  const [chats, setChats] = useState([
    {
      id: 1,
      title: "New Chat",
      messages: [
        { id: 1, sender: "bot", text: "Hello! I'm your AI assistant 🤖.", timestamp: new Date() }
      ],
    },
  ]);
  const [activeChatId, setActiveChatId] = useState(1);
  const [input, setInput] = useState("");
  const [isTyping, setIsTyping] = useState(false);
  const messagesEndRef = useRef(null);

  const activeChat = chats.find(chat => chat.id === activeChatId);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [activeChat, isTyping]);

  const formatTime = (date) =>
    date.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });

  const generateTitle = (messages) => {
    if (!messages || messages.length === 0) return "New Chat";
    const firstUserMsg = messages.find(msg => msg.sender === "user");
    if (firstUserMsg) {
      return firstUserMsg.text.length > 20
        ? firstUserMsg.text.substring(0, 20) + "..."
        : firstUserMsg.text;
    }
    return "New Chat";
  };

  const handleSend = () => {
    if (!input.trim()) return;

    // Add user message
    setChats(prevChats =>
      prevChats.map(chat => {
        if (chat.id === activeChatId) {
          const updatedMessages = [
            ...chat.messages,
            { id: Date.now(), sender: "user", text: input, timestamp: new Date() },
          ];
          return {
            ...chat,
            messages: updatedMessages,
            title: generateTitle(updatedMessages),
          };
        }
        return chat;
      })
    );

    const userMessage = input;
    setInput("");
    setIsTyping(true);

    // 🔹 Call Flask backend instead of simulating
    fetch("http://localhost:5000/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: userMessage }),
    })
      .then(res => res.json())
      .then(data => {
        setChats(prevChats =>
          prevChats.map(chat => {
            if (chat.id === activeChatId) {
              return {
                ...chat,
                messages: [
                  ...chat.messages,
                  { id: Date.now() + 1, sender: "bot", text: data.response, timestamp: new Date() },
                ],
              };
            }
            return chat;
          })
        );
      })
      .catch(err => {
        console.error("Error:", err);
        setChats(prevChats =>
          prevChats.map(chat => {
            if (chat.id === activeChatId) {
              return {
                ...chat,
                messages: [
                  ...chat.messages,
                  { id: Date.now() + 1, sender: "bot", text: "⚠️ Backend error. Please try again.", timestamp: new Date() },
                ],
              };
            }
            return chat;
          })
        );
      })
      .finally(() => setIsTyping(false));
  };

  const handleKeyPress = (e) => {
    if (e.key === "Enter") handleSend();
  };

  const handleNewChat = () => {
    const newChat = {
      id: Date.now(),
      title: "New Chat",
      messages: [
        { id: Date.now(), sender: "bot", text: "Hello! I'm your AI assistant 🤖.", timestamp: new Date() }
      ],
    };
    setChats([newChat, ...chats]);
    setActiveChatId(newChat.id);
  };

  return (
    <div className="chat-container">
      <div className="sidebar">
        <h2>AI Chat</h2>
        <button className="new-chat-btn" onClick={handleNewChat}>+ New Chat</button>
        <h3>Chat History</h3>
        <ul>
          {chats.map(chat => (
            <li
              key={chat.id}
              className={chat.id === activeChatId ? "active-chat" : ""}
              onClick={() => setActiveChatId(chat.id)}
            >
              {chat.title}
            </li>
          ))}
        </ul>
      </div>

      <div className="chat-main">
        <div className="chat-messages">
          {activeChat?.messages.map(msg => (
            <div key={msg.id} className={`message ${msg.sender === "user" ? "user" : "bot"}`}>
              {msg.sender === "bot" && <img src={botAvatar} alt="Bot" className="bot-avatar" />}
              <div className="message-content">
                <span>{msg.text}</span>
                <span className="timestamp">{formatTime(msg.timestamp)}</span>
              </div>
            </div>
          ))}

          {isTyping && (
            <div className="message bot typing">
              <img src={botAvatar} alt="Bot" className="bot-avatar" />
              <div className="message-content">
                <span className="typing-dots"><span></span><span></span><span></span></span>
              </div>
            </div>
          )}
          <div ref={messagesEndRef} />
        </div>

        <div className="chat-input">
          <input
            type="text"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyPress={handleKeyPress}
            placeholder="Type your message..."
          />
          <button onClick={handleSend}>Send</button>
        </div>
      </div>
    </div>
  );
};

export default ChatApp;
