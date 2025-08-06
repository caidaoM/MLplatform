import numpy as np
from keras.layers import LSTM, Activation, Dense, Dropout
from keras.models import Sequential, load_model
from keras.optimizers import (SGD, Adadelta, Adagrad, Adam, Adamax, Nadam,
                              RMSprop, TFOptimizer)
import keras
from sqlserver.sqlserver import SQL
from Train.KERASTrain import KERASTrain
import json as js
import pickle
from sklearn.preprocessing import MinMaxScaler, StandardScaler


class LSTMTimeSeries(KERASTrain):
    """
        LSTM时间序列算法：
        依赖：
        tensorflow: 1.8.0
        keras:2.2.4
    """

    def __init__(self, name="LSTM时间序列"):
        self.name = name

        self.pmml = False
        self.params_dict = {"sequence_length": 12, "loss": "mse", "optimizer": "SGD", "learning_rate": 0.01,
                            "epochs": 1, "b_size": 32,
                            "layers": [{"neurons": 4, "activation": "tanh"}, {"neurons": 4, "activation": "tanh"},
                                       {"neurons": 4, "activation": "tanh"}], "scaler_method": "std"}
        super().__init__()

    def create_dataset(self, dataset, look_back):
        # 这里的look_back与timestep相同
        dataX, dataY = [], []

        for i in range(len(dataset) - look_back):
            x = dataset[i:(i + look_back)]
            dataX.append(x)
            dataY.append(dataset[i + look_back])
        return np.array(dataX), np.array(dataY)

    def data_split(self, dataset, look_back):
        # 这里的look_back与timestep相同

        dataX, dataY = [], []

        for i in range(len(dataset) - look_back):
            a = dataset[i:(i + look_back)]
            dataX.append(a)
            dataY.append(dataset[i + look_back])
        return np.array(dataX), np.array(dataY)

    def create_dataset2(self, scaler_method, dataset, look_back):
        if scaler_method == "std":
            self.scaler = StandardScaler()
        elif scaler_method == "minmax":
            self.scaler = MinMaxScaler()

        dataset = dataset.reshape(-1, 1)
        dataset = self.scaler.fit_transform(dataset)
        # if self.sava==True:
        #     joblib.dump(self.scaler, os.path.join(self.modeldir,self.scalername))
        dataset = dataset.reshape(-1)
        dataX, dataY = self.data_split(dataset, look_back)

        train_dataX = dataX
        trainY = dataY
        test_dataX = dataset[-look_back:].reshape(1, -1)
        testY = []
        return train_dataX, trainY, test_dataX, testY

    def generator(self, dataX, dataY, batch_size, random=False):
        '''Yield a generator of training data from filename on given list of cols split for train/test'''
        if batch_size > len(dataX):
            batch_size = len(dataX)
        while random:
            # row = np.random.randint(0,len(x_train),size=batch_size)
            row = np.random.randint(0, len(dataX), size=batch_size)
            # x = np.zeros((batch_size,dataX.shape[-1]))
            # y = np.zeros((batch_size,))
            x = dataX[row].reshape((batch_size, dataX.shape[-1], 1))
            y = dataY[row]
            yield x, y
        while (not random):
            for i in range(len(dataX) - batch_size):
                x = dataX[i:i + batch_size].reshape((batch_size, dataX.shape[-1], 1))
                y = dataY[i:i + batch_size]
                yield x, y
            i = len(dataX) - batch_size

    def build_model(self):
        self.model = Sequential()
        # 根据json搭建LSTM网络
        neurons_f = self.params_dict['layers'][0]['neurons']
        self.model.add(LSTM(neurons_f, return_sequences=True, input_shape=(None, 1)))

        for layer in (self.params_dict['layers'][1:-1]):
            neurons = layer['neurons']  # 神经元
            self.model.add(LSTM(neurons, return_sequences=True))
        neurons_e = self.params_dict['layers'][-1]['neurons']
        self.model.add(LSTM(neurons_e))
        self.model.add(Dropout(0.2))
        self.model.add(Dense(1))
        # 设置损失函数和优化方法
        optimizer = self.params_dict['optimizer']
        lr = self.params_dict['learning_rate']
        all_optimizers = {
            'SGD': SGD(lr=lr),
            'Rmsprop': RMSprop(lr=lr),
            'Adagrad': Adagrad(lr=lr),
            'adam': Adam(lr=lr)
        }
        self.model.compile(loss=self.params_dict['loss'], optimizer=all_optimizers[optimizer])

    def train_from_sql_pmml(self, **jdata):
        """
        1.从数据库中读取数据，并将数据处理成LSTM算法需要的格式[特征，步长，标签]
        2.对json中的modelParams修饰，补全网络结构
        3.调用父类build_model方法构建网络
        4.训练LSTM模型，并保存为hdf5模型文件
        :param jdata: 详见文档
        :return: reMess:训练结果
        """
        try:
            keras.backend.clear_session()
            super().data_read(**jdata)
            super().set_params(**jdata["modelParams"])
            sequence_length = self.params_dict["sequence_length"]

            epochs = self.params_dict["epochs"]
            b_size = self.params_dict["b_size"]
            # pre_len=self.params_dict["pre_len"]
            # import matplotlib.pyplot as plt
            # plt.plot(self.features)
            # plt.show()
            scaler_method = self.params_dict["scaler_method"]
            train_dataX, trainY, test_dataX, testY = self.create_dataset2(scaler_method, self.features, sequence_length)

            trainX = np.reshape(train_dataX, (train_dataX.shape[0], train_dataX.shape[1], 1))

            # import matplotlib.pyplot as plt
            # plt.plot(self.features)
            # plt.show()
            # dataX, dataY=self.create_dataset(self.features,sequence_length)
            # test_dataX=self.features[-sequence_length:]
            # steps_per_epoch=len(dataX)//b_size
            # generator=self.generator(dataX, dataY,b_size,random=False)
            # dataX=np.reshape(dataX, (dataX.shape[0], dataX.shape[1], 1))
            self.build_model()  # 构建模型,模型编译,参数为jdata
            # reMess = super().train_generator(generator, steps_per_epoch, epochs=epochs, batch_size=b_size,test_dataX=test_dataX, **jdata)
            reMess = super().train_from_sql_pmml(trainX, trainY, epochs=epochs, batch_size=b_size,
                                                 test_dataX=self.features, **jdata)
            return reMess

        except KeyError as e:
            # 返回错误信息
            t = str(type(e))
            t = t.split("'")[-2]
            e = str(e).replace('"', "'")
            return 'failed, {t}: wrong input: {e}'.format(t=t, e=e)
        except MemoryError as e:
            return 'failed,内存不足'
        except Exception as e:
            # 返回错误信息(全部类型)
            t = str(type(e))
            t = t.split("'")[-2]
            e = str(e).replace('"', "'")
            return 'failed,{t}: {e}'.format(t=t, e=e)

    def predict(self, **jdata):
        try:
            keras.backend.clear_session()
            if "modelDBInfo" in jdata.keys():
                # 查询入参是否包含"dataDBInfo"
                self.model_SQL = SQL(**jdata["modelDBInfo"])
            # 划分为数据和标签
            modelId = jdata['modelId']
            k = jdata['predictParams'].get("k", 1)

            # data_cols.extend(list(jdata['labelColumns']))

            model = js.loads(pickle.loads(self.model_SQL.read_model(modelId, model_path=True)))

            model_path = model["model_path"]
            # test_dataX=np.array(model["test_dataX"]).reshape(1,-1)
            data = np.array(model['whole_data'])
            # print(data)
            sequence_length = model["sequence_length"]
            scaler_method = model["scaler_method"]
            train_dataX, trainY, test_dataX, testY = self.create_dataset2(scaler_method, data, sequence_length)

            model_load = load_model(model_path)
            # model_load=pickle.loads(model)
            # predict = model_load.predict(k)

            test_dataY = test_dataX
            for i in range(0, k):
                testX = np.reshape(test_dataX, (test_dataX.shape[0], test_dataX.shape[1], 1))
                Predict = model_load.predict(testX)
                test_dataY = np.column_stack((test_dataY, Predict))
                test_dataX = test_dataY[:, i + 1:]
            testPredict = test_dataY[:, -k:].reshape(-1,1)
            testPredict = self.scaler.inverse_transform(testPredict)
            predict = js.dumps(testPredict.tolist())
            return {"status": "success", "predict": predict}

            # import matplotlib.pyplot as plt
            # pd.DataFrame({
            #     # 'origin': self.features,
            #     'pred': predict
            # }).plot(legend=True)
            # plt.show()

        except Exception as e:
            # 返回错误信息(全部类型)
            t = str(type(e))
            t = t.split("'")[-2]
            e = str(e).replace('"', "'")
            reMess = 'failed,{t}: {e}'.format(t=t, e=e)
            return {"status": "failed", "message": reMess}

    def examination(self, jdata, max_k):
        if jdata["modelParams"]["sequence_length"] > max_k:
            raise ValueError("序列步长不能大于数据总长度")
