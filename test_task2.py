from traffic_model import load_or_train_model, predict_traffic_batch, predict_single, get_model_info

m = load_or_train_model()
print('Model loaded:', type(m))
print('Predict batch:', predict_traffic_batch(m, [17], [4], ['Clear']))
print('Predict single:', predict_single(m, 17, 4, 'Clear'))
print('Model info:', get_model_info())
