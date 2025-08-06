import datetime as dt
import os

import numpy as np
import pandas as pd
import tensorflow as tf
from keras import optimizers
from keras.callbacks import EarlyStopping, ModelCheckpoint
from numpy import newaxis
from keras.models import Sequential, load_model
from sqlserver.sqlserver import SQL
import json as js
import math
from sqlserver.sqlserver import datasplit


class KERASTrain():
    """A class for an building and inferencing an lstm model"""

    def __init__(self):
        self.importantce={}

    def load_model(self, filepath):
        print('[Model] Loading model from file %s' % filepath)
        self.model = load_model(filepath)

    # 模型构建
    def data_read(self,**jdata):
        if "dataDBInfo" in jdata.keys():
            #查询入参是否包含"dataDBInfo"
            self.data_SQL = SQL(**jdata["dataDBInfo"])
        if "modelDBInfo" in jdata.keys():
            #查询入参是否包含"dataDBInfo"
            self.model_SQL = SQL(**jdata["modelDBInfo"])
        #划分为数据和标签
        data_cols = list(jdata['dataColumns'])
        # data_cols.extend(list(jdata['labelColumns']))
        self.features= self.data_SQL.read_data(table=jdata['inputTable'], data_cols=data_cols,reviewData=jdata.get("reviewData","0"))
        self.features, jdata['dataColumns']=datasplit(self.features,jdata['dataColumns'])
        self.examination(jdata,len(self.features))
        self.features=np.array(self.features)
        self.features=self.features.reshape(self.features.shape[0])

    def set_params(self, **jdata):
        """
        设置模型参数
        :param jdata: 模型参数键值
        只将模型参数包含的超参赋值给模型
        :return:
        """
        params=self.params_dict
        for k,v in jdata.items():
            if k not in params.keys():
                raise ValueError("传入参数含有模型中不包含的参数")
            else:
                if v=="None":
                    v=None
                self.params_dict[k]=v

    def train_from_sql_pmml(self,dataX, dataY, epochs, batch_size,test_dataX, **jdata):

        # callbacks = [
        #     EarlyStopping(monitor='val_loss', patience=2),
        #     ModelCheckpoint(filepath=save_fname, monitor='val_loss', save_best_only=True)
        # ]

        # with graph.as_default():
        self.model.fit(dataX,dataY,epochs=epochs,batch_size=batch_size, verbose=0)
        # 保存模型到本地
        self.model_dir="./models/" + jdata["modelId"]+"/"
        self._mkdir(self.model_dir)
        self.modelpath=self.model_dir+ jdata["modelId"]+ ".h5"
        self.save_model()
        # 保存模型数据库
        if "modelDBInfo" in jdata.keys():
            #查询入参是否包含"dataDBInfo"
            self.model_SQL = SQL(**jdata["modelDBInfo"])

        if test_dataX is None:
            write_path=js.dumps({"model_path":self.modelpath, "model_type": "h5"})
        else:
            write_path=js.dumps({"model_path":self.modelpath,"whole_data":test_dataX.tolist(),"sequence_length":jdata["modelParams"]["sequence_length"],"scaler_method":
                jdata["modelParams"]["scaler_method"], "model_type": "h5"})



        if "modelName" in jdata.keys():
            reMess = self.model_SQL.write_api_model(jdata, self.importantce, write_path, pmml=self.pmml, path=True)
        else:
            reMess=self.model_SQL.write_model(jdata,self.importantce,write_path,pmml=self.pmml,path=True)
        return reMess

    def train_generator(self,generator,steps_per_epoch, epochs, batch_size,test_dataX=None, **jdata):

        self.model_dir="./models/" + jdata["modelId"]+"/"
        self._mkdir(self.model_dir)
        self.modelpath=self.model_dir+ jdata["modelId"]+ ".h5"
        if test_dataX is None:
            write_path=js.dumps({"model_path":self.modelpath, "model_type": "h5"})
        else:
            write_path=js.dumps({"model_path":self.modelpath,"test_dataX":test_dataX.tolist(), "model_type": "h5"})
        callbacks = [
            ModelCheckpoint(filepath=self.modelpath, monitor='loss', save_best_only=False)
        ]
        trained_model=self.model.fit_generator(
            generator,
            steps_per_epoch=steps_per_epoch,
            epochs=epochs,
            callbacks=callbacks,
            workers=1,
            verbose=1
        )
        if math.isnan(trained_model.history['loss'][0]):
            return 'failed,模型训练失败，loss未收敛'
        if "modelDBInfo" in jdata.keys():
            #查询入参是否包含"dataDBInfo"
            self.model_SQL = SQL(**jdata["modelDBInfo"])

        if "modelName" in jdata.keys():
            reMess = self.model_SQL.write_api_model(jdata, self.importantce, write_path, pmml=self.pmml, path=True)
        else:
            reMess=self.model_SQL.write_model(jdata,self.importantce,write_path,pmml=self.pmml,path=True)


        return reMess

    def _mkdir(self, path):
        """
        创建文件夹(保存pkl模型时使用)
        :param path: 创建路径 str(需要是合法路径)
        :return:
        """
        if not os.path.exists(path):
            os.makedirs(path)

    def save_model(self):
        print('当前文件夹{}'.format(os.getcwd()))
        self.model.save(self.modelpath)

    def examination(self,jdata,max_k):
        pass
