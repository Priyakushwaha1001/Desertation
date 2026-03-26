require "httparty"
require "base64"

class CurrenciesController < ApplicationController
  # GET /
  def index
    @health = check_api_health
  end

  # GET /currencies/health
  def health
    render json: check_api_health
  end

  # POST /currencies/predict
  def predict
    unless params[:image].present?
      return render json: { error: "No image provided" }, status: :unprocessable_entity
    end

    result = send_to_python_api(params[:image], params[:gradcam] != "false")

    respond_to do |format|
      format.html { render :result, locals: { result: result, original_image: params[:image] } }
      format.json { render json: result }
    end
  rescue => e
    respond_to do |format|
      format.html { render :result, locals: { result: { "error" => e.message }, original_image: params[:image] } }
      format.json { render json: { error: e.message }, status: :service_unavailable }
    end
  end

  private

  def check_api_health
    response = HTTParty.get("#{PYTHON_API_URL}/health", timeout: 5)
    response.parsed_response
  rescue => e
    { "status" => "unreachable", "error" => e.message }
  end

  def send_to_python_api(image_file, include_gradcam = true)
    if image_file.respond_to?(:read)
      # Uploaded file
      response = HTTParty.post(
        "#{PYTHON_API_URL}/predict",
        body:    { image: image_file, gradcam: include_gradcam.to_s },
        timeout: 30
      )
    elsif image_file.is_a?(String) && image_file.start_with?("data:")
      # Base64 data URL from camera
      base64_data = image_file.split(",", 2).last
      response = HTTParty.post(
        "#{PYTHON_API_URL}/predict_base64",
        body:    { image: base64_data, gradcam: include_gradcam }.to_json,
        headers: { "Content-Type" => "application/json" },
        timeout: 30
      )
    else
      return { "error" => "Unsupported image format" }
    end

    if response.code == 200
      response.parsed_response
    else
      { "error" => "API returned #{response.code}: #{response.body}" }
    end
  rescue Net::ReadTimeout, Net::OpenTimeout
    { "error" => "Python API timed out. Is it running? Start it with: python app.py" }
  end
end
