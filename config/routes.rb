Rails.application.routes.draw do
  root "currencies#index"

  resources :currencies, only: [] do
    collection do
      post :predict
      get  :health
    end
  end
end
