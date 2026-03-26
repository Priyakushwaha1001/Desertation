class ApplicationController < ActionController::Base
  # Python inference service URL (override with env var in production)
  PYTHON_API_URL = ENV.fetch("PYTHON_API_URL", "http://localhost:5001")
end
