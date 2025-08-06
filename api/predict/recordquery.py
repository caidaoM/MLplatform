"""
API 调用记录查询
@Author  : yangchch
@Time    : 2020/12/15 9:16
"""
import os
from datetime import datetime

from api.predict.datadeal import Api_info
from sqlserver.sqlserver import SQL

class RecordQuery():

    def __init__(self):
        self.record_file = os.path.join(os.path.dirname(__file__), 'record.txt')
        self.APIRECORD_TABLE_NAME = 'apirecord'
        self.columns = {'ipaddr': 'varchar(32)', 'requesttype': 'varchar(32)', 'content': 'varchar(256)', 'time': 'datetime'}

    def save_record(self, ip_addr:str, requesttype:str, **json):
        """
        :return:
        """
        try:
            records = dict()
            records['time'] = datetime.now().__format__('%Y-%m-%d %H:%M:%S')
            records['content'] = json
            records['ipaddr'] = ip_addr
            records['requesttype'] = requesttype


            db = self.cn_db()
            if db.check_exist_table(self.APIRECORD_TABLE_NAME):
                reMess = db.insert_data(self.APIRECORD_TABLE_NAME, **records)
            else:
                db.create_table(self.APIRECORD_TABLE_NAME, **self.columns)
                reMess = db.insert_data(self.APIRECORD_TABLE_NAME, **records)

            return reMess
        except Exception as e:
            t = str(type(e)).split("'")[-2]
            e = str(e).replace('"', "'")
            return 'failed,{t}: {e}'.format(t=t, e=e)

    def read_record(self):
        try:
            db = self.cn_db()
            if db.check_exist_table(self.APIRECORD_TABLE_NAME):
                df = db.read_data(self.APIRECORD_TABLE_NAME, check_dateformat=False)
                content = df.to_dict(orient='records')
            else:
                content = []

            return content
        except Exception as e:
            t = str(type(e)).split("'")[-2]
            e = str(e).replace('"', "'")
            return 'failed,{t}: {e}'.format(t=t, e=e)

    def cn_db(self):
        dbinfo = Api_info()
        db = SQL(**dbinfo["modelDBInfo"])
        return db

if __name__ == '__main__':
    cn = {'a':100, 'v':200, 'd':400, 'e':800}
    rq = RecordQuery()
    print(rq.read_record())